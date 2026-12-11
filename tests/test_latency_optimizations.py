"""Unit tests for RAG, query rewriter, LLM client, and TTS latency optimizations."""

from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import sys
import time
import types as py_types
import wave
from pathlib import Path
from types import SimpleNamespace

import faiss
import numpy as np
import pytest
from google.genai import types as genai_types

from app import config as app_config
from app import llm_client
from app.config import RetrievalConfig
from app.lexical_index import LexicalIndex
from app.query_rewriter import needs_rewrite
from app.retrieval import HybridRetriever


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _reset_llm_state(monkeypatch):
    llm_client.clear_query_embedding_cache()
    llm_client.reset_model_cache()
    monkeypatch.setattr(app_config, "LLM_LOW_LATENCY_THINKING", True)
    yield
    llm_client.clear_query_embedding_cache()
    llm_client.reset_model_cache()


class TestThinkingConfig:
    def test_gemini_3x_flash_uses_minimal_thinking(self):
        for model in ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3-flash-preview"):
            tc = llm_client._low_latency_thinking_config(model)
            assert tc is not None
            assert tc.thinking_level == genai_types.ThinkingLevel.MINIMAL

    def test_gemini_25_uses_zero_thinking_budget(self):
        for model in ("gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.5-flash-lite"):
            tc = llm_client._low_latency_thinking_config(model)
            assert tc is not None
            assert tc.thinking_budget == 0

    def test_unsupported_model_returns_none(self):
        assert llm_client._low_latency_thinking_config("gemini-4-neon") is None

    def test_disabled_flag_returns_none(self, monkeypatch):
        monkeypatch.setattr(app_config, "LLM_LOW_LATENCY_THINKING", False)
        assert llm_client._low_latency_thinking_config("gemini-3.5-flash-lite") is None
        assert llm_client._low_latency_thinking_config("gemini-2.5-flash") is None


class TestCallLlmStreamFallback:
    def test_stream_falls_back_along_model_chain_and_caches_working_model(self, monkeypatch):
        calls: list[tuple[str, object]] = []

        class _FakeModels:
            def generate_content_stream(self, *, model, contents, config):
                calls.append((model, getattr(config, "thinking_config", None)))
                if model == "gemini-3.5-flash-lite":
                    raise RuntimeError("404 NOT_FOUND")
                return [
                    SimpleNamespace(text="Hello! This is a complete "),
                    SimpleNamespace(text="academic answer."),
                ]

        monkeypatch.setattr(llm_client, "get_client", lambda api_key=None: SimpleNamespace(models=_FakeModels()))
        monkeypatch.setattr(llm_client, "call_llm", lambda *a, **k: pytest.fail("call_llm fallback should not run"))

        chunks = list(llm_client.call_llm_stream("hi", model="gemini-3.5-flash-lite"))
        assert chunks == ["Hello! This is a complete ", "academic answer."]
        assert calls[0][0] == "gemini-3.5-flash-lite"
        assert calls[1][0] == "gemini-2.5-flash"
        assert llm_client.effective_model("gemini-3.5-flash-lite") == "gemini-2.5-flash"

    def test_stream_transient_429_falls_back_without_pinning_working_model(self, monkeypatch):
        calls: list[str] = []

        class _FakeModels:
            def generate_content_stream(self, *, model, contents, config):
                calls.append(model)
                if model == "gemini-3.5-flash-lite":
                    raise RuntimeError("429 RESOURCE_EXHAUSTED")
                return [SimpleNamespace(text="Transient fallback complete academic answer.")]

        monkeypatch.setattr(llm_client, "get_client", lambda api_key=None: SimpleNamespace(models=_FakeModels()))
        monkeypatch.setattr(llm_client, "call_llm", lambda *a, **k: pytest.fail("call_llm fallback should not run"))

        chunks = list(llm_client.call_llm_stream("hi", model="gemini-3.5-flash-lite"))
        assert calls == ["gemini-3.5-flash-lite", "gemini-2.5-flash"]
        assert "".join(chunks) == "Transient fallback complete academic answer."
        assert llm_client.effective_model("gemini-3.5-flash-lite") == "gemini-3.5-flash-lite"

    def test_generate_429_fails_fast_to_fallback_without_sleeping(self, monkeypatch):
        calls: list[str] = []

        def _fake_generate_once(*, model, **kwargs):
            calls.append(model)
            if model == "gemini-3.5-flash-lite":
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            return "fast fallback response"

        monkeypatch.setattr(llm_client, "_generate_once", _fake_generate_once)
        monkeypatch.setattr(llm_client.time, "sleep", lambda *a, **k: pytest.fail("time.sleep must not be called when fallback exists"))

        result = llm_client.call_llm("hi", model="gemini-3.5-flash-lite", raise_on_error=True)
        assert result == "fast fallback response"
        assert calls == ["gemini-3.5-flash-lite", "gemini-2.5-flash"]
        assert llm_client.effective_model("gemini-3.5-flash-lite") == "gemini-3.5-flash-lite"

    def test_stream_retries_same_model_without_thinking_on_400_thinking_error(self, monkeypatch):
        calls: list[tuple[str, object]] = []

        class _FakeModels:
            def generate_content_stream(self, *, model, contents, config):
                tc = getattr(config, "thinking_config", None)
                calls.append((model, tc))
                if tc is not None:
                    raise RuntimeError("400 INVALID_ARGUMENT: thinking_level is not supported")
                return [SimpleNamespace(text="Clean stream")]

        monkeypatch.setattr(llm_client, "get_client", lambda api_key=None: SimpleNamespace(models=_FakeModels()))
        chunks = list(llm_client.call_llm_stream("hi", model="gemini-3.5-flash-lite"))
        assert chunks == ["Clean stream"]
        assert len(calls) == 2
        assert calls[0][0] == "gemini-3.5-flash-lite" and calls[0][1] is not None
        assert calls[1][0] == "gemini-3.5-flash-lite" and calls[1][1] is None

    def test_stream_retries_on_bare_greeting_premature_eos(self, monkeypatch):
        attempts = {"count": 0}

        class _FakeModels:
            def generate_content_stream(self, *, model, contents, config):
                attempts["count"] += 1
                if attempts["count"] == 1:
                    return [SimpleNamespace(text="Hello!")]
                return [
                    SimpleNamespace(text="Hello! "),
                    SimpleNamespace(text="At IIIT Naya Raipur, the minimum CPI is eight point zero."),
                ]

        monkeypatch.setattr(llm_client, "get_client", lambda api_key=None: SimpleNamespace(models=_FakeModels()))
        monkeypatch.setattr(llm_client, "call_llm", lambda *a, **k: pytest.fail("call_llm fallback should not run"))

        chunks = list(llm_client.call_llm_stream("question", model="gemini-3.5-flash-lite"))
        assert attempts["count"] == 2
        assert "".join(chunks) == "Hello! At IIIT Naya Raipur, the minimum CPI is eight point zero."

    def test_stream_retries_when_exception_occurs_right_after_greeting(self, monkeypatch):
        calls: list[str] = []

        class _FakeModels:
            def generate_content_stream(self, *, model, contents, config):
                calls.append(model)
                if model == "gemini-3.5-flash-lite":
                    def _gen():
                        yield SimpleNamespace(text="Hello!")
                        raise RuntimeError("503 UNAVAILABLE")
                    return _gen()
                return [SimpleNamespace(text="Fallback complete academic answer with citation.")]

        monkeypatch.setattr(llm_client, "get_client", lambda api_key=None: SimpleNamespace(models=_FakeModels()))
        monkeypatch.setattr(llm_client, "call_llm", lambda *a, **k: pytest.fail("call_llm fallback should not run"))

        chunks = list(llm_client.call_llm_stream("question", model="gemini-3.5-flash-lite"))
        assert calls == ["gemini-3.5-flash-lite", "gemini-2.5-flash"]
        assert "".join(chunks) == "Fallback complete academic answer with citation."


class TestNormalizedEmbeddingCache:
    def test_whitespace_and_case_variants_hit_cache(self, monkeypatch):
        calls = {"count": 0, "queries": []}

        def _fake_embed(texts, **kwargs):
            calls["count"] += 1
            calls["queries"].extend(texts)
            return [[0.25, 0.5, 0.75]]

        monkeypatch.setattr(llm_client, "embed_texts", _fake_embed)

        v1 = llm_client.get_query_embedding("  Hostel   Fee? ")
        v2 = llm_client.get_query_embedding("hostel fee?")
        assert v1 == v2 == [0.25, 0.5, 0.75]
        assert calls["count"] == 1
        assert calls["queries"] == ["  Hostel   Fee? "]


class TestTurn1RewriteControl:
    def test_translate_indic_false_skips_turn1_indic_queries(self):
        assert needs_rewrite("छात्रावास के फीस कतेक हे?", None, translate_indic=False) is False
        assert needs_rewrite("आईआईआईटी नया रायपुर में प्रवेश कैसे लें?", [], translate_indic=False) is False
        assert needs_rewrite("hostel ki fees kitni hai", None, translate_indic=False) is False
        assert needs_rewrite(
            "hostel ki fees kitni hai",
            [{"role": "user", "content": "hi"}],
            translate_indic=False,
        ) is False

    def test_translate_indic_false_still_rewrites_followup_with_assistant_history(self):
        history = [
            {"role": "user", "content": "Tell me about B.Tech CSE"},
            {"role": "assistant", "content": "B.Tech CSE is a 4-year program."},
        ]
        assert needs_rewrite("What is its fees?", history, translate_indic=False) is True
        assert needs_rewrite("ओखर फीस कतेक हे?", history, translate_indic=False) is True
        assert needs_rewrite("इसके लिए क्या योग्यता है?", history, translate_indic=False) is True


class TestHybridRetrieverTurn1AndRescue:
    @staticmethod
    def _build_retriever() -> HybridRetriever:
        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever.index_dir = PROJECT_ROOT / "index"
        retriever.config = RetrievalConfig()
        retriever.index_info = {"embedding_task_type": "RETRIEVAL_QUERY"}
        retriever.metadata = [
            {
                "chunk_index": 0,
                "text": "Hostel fee is Rs 15000 per semester and mess advance is Rs 25000.",
                "page_numbers": [15],
                "section_title": "Fee Type",
                "heading_path": ["FEES", "Fee Type"],
                "source_document": "btech_admission_brochure_2026.md",
            },
            {
                "chunk_index": 1,
                "text": "CMIT Fellowship requires minimum 6.5 CPI or 60 percent marks.",
                "page_numbers": [4],
                "section_title": "Scholarship Eligibility",
                "heading_path": ["FELLOWSHIP", "Scholarship Eligibility"],
                "source_document": "mtech_dsai_cmit_fellowship_2026.md",
            },
        ]
        index = faiss.IndexFlatIP(3)
        vectors = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )
        index.add(vectors)
        retriever.index = index
        retriever.lexical_index = LexicalIndex.from_metadata(retriever.metadata)
        return retriever

    def test_skips_turn1_indic_rewrite_on_high_confidence_hit(self, monkeypatch):
        retriever = self._build_retriever()
        rewrite_calls = []

        monkeypatch.setattr(
            llm_client,
            "get_query_embedding",
            lambda q, **kw: [0.95, 0.0, 0.312],  # cosine ~0.95 with doc 0
        )
        monkeypatch.setattr(
            "app.query_rewriter.rewrite_query",
            lambda *a, **kw: rewrite_calls.append(a) or "should not run",
        )

        outcome = retriever.retrieve(
            "छात्रावास के फीस कतेक हे?",
            config=RetrievalConfig(use_query_rewrite=True, use_crosslingual_turn1=True, use_rerank=False),
        )
        assert outcome.refused is False
        assert outcome.was_rewritten is False
        assert rewrite_calls == []
        assert outcome.contexts[0].chunk_index == 0

    def test_triggers_adaptive_rescue_on_borderline_refused_indic(self, monkeypatch):
        retriever = self._build_retriever()
        rewrite_calls = []

        def _fake_embed(q, **kw):
            if "scholarship" in q.lower():
                return [0.0, 0.90, 0.435]  # cosine 0.90 with doc 1
            return [0.0, 0.62, 0.785]  # cosine 0.62 (>= 0.61 rescue floor, < 0.65 threshold)

        monkeypatch.setattr(llm_client, "get_query_embedding", _fake_embed)
        monkeypatch.setattr(
            "app.query_rewriter.rewrite_query",
            lambda q, hist, **kw: (
                rewrite_calls.append((q, kw.get("force")))
                or "What are the scholarship eligibility marks or CPI criteria?"
            ),
        )

        outcome = retriever.retrieve(
            "स्कॉलरशिप बर कतेक नंबर लाना पड़ही संगी?",
            config=RetrievalConfig(use_query_rewrite=True, use_crosslingual_turn1=True, use_rerank=False),
        )
        assert len(rewrite_calls) == 1
        assert rewrite_calls[0][1] is True
        assert outcome.was_rewritten is True
        assert outcome.refused is False
        assert outcome.contexts[0].chunk_index == 1

    def test_skips_rescue_on_low_score_oos_indic(self, monkeypatch):
        retriever = self._build_retriever()
        rewrite_calls = []

        monkeypatch.setattr(
            llm_client,
            "get_query_embedding",
            lambda q, **kw: [0.595, 0.0, 0.804],  # cosine 0.595 (< 0.61 floor)
        )
        monkeypatch.setattr(
            "app.query_rewriter.rewrite_query",
            lambda *a, **kw: rewrite_calls.append(a) or "should not run",
        )

        outcome = retriever.retrieve(
            "भारत के प्रधानमंत्री कौन हैं?",
            config=RetrievalConfig(use_query_rewrite=True, use_crosslingual_turn1=True, use_rerank=False),
        )
        assert outcome.refused is True
        assert outcome.was_rewritten is False
        assert rewrite_calls == []


class TestTTSServerLatencyFixes:
    @staticmethod
    def _load_tts_server(monkeypatch):
        def _fake_wav_write(buf, rate, arr):
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(rate)
                wf.writeframes(np.asarray(arr, dtype=np.int16).tobytes())

        fake_scipy = py_types.ModuleType("scipy")
        fake_scipy_io = py_types.ModuleType("scipy.io")
        fake_wavfile = py_types.ModuleType("scipy.io.wavfile")
        fake_wavfile.write = _fake_wav_write
        fake_scipy_io.wavfile = fake_wavfile
        fake_scipy.io = fake_scipy_io

        fake_streaming = py_types.ModuleType("streaming_tts")

        class _DummyEngine:
            sample_rate = 22050
            use_cuda = False

            def __init__(self, *a, **kw):
                pass

        fake_streaming.StreamingChhattisgarhiTTS = _DummyEngine

        monkeypatch.setitem(sys.modules, "scipy", fake_scipy)
        monkeypatch.setitem(sys.modules, "scipy.io", fake_scipy_io)
        monkeypatch.setitem(sys.modules, "scipy.io.wavfile", fake_wavfile)
        monkeypatch.setitem(sys.modules, "streaming_tts", fake_streaming)

        spec = importlib.util.spec_from_file_location(
            "tts_server_under_test",
            PROJECT_ROOT / "TTS" / "tts_server.py",
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        return mod

    def test_stream_finish_uses_sample_rate_without_loading_vits_engine(self, monkeypatch):
        tts_mod = self._load_tts_server(monkeypatch)
        monkeypatch.setattr(
            tts_mod,
            "get_engine",
            lambda *a, **kw: pytest.fail("get_engine must not be called in stream_finish"),
        )
        sess = tts_mod.AudioSession("sapi-only", voice="Female")
        sess.chunks.append(np.ones(2205, dtype=np.float32) * 0.25)
        tts_mod.active_sessions["sapi-only"] = sess

        async def _run():
            return await tts_mod.stream_finish(tts_mod.StreamFinishRequest(session_id="sapi-only"))

        try:
            res = asyncio.run(_run())
        finally:
            tts_mod.active_sessions.pop("sapi-only", None)

        assert res["status"] == "done"
        assert res["total_duration"] == pytest.approx(0.1, abs=0.01)
        assert isinstance(res["audio_base64"], str) and len(res["audio_base64"]) > 20

    def test_ws_audio_wakes_immediately_without_200ms_race(self, monkeypatch):
        tts_mod = self._load_tts_server(monkeypatch)
        sess = tts_mod.AudioSession("ws-fast", voice="Female")
        tts_mod.active_sessions["ws-fast"] = sess
        # Replace worker task with no-op so we drive packet_history directly
        sess.worker_task = object()

        real_sleep = asyncio.sleep

        async def _fast_grace_sleep(delay):
            await real_sleep(0.005 if delay >= 1.0 else delay)

        monkeypatch.setattr(tts_mod.asyncio, "sleep", _fast_grace_sleep)

        sent_events: list[tuple[str, object]] = []

        class _FakeWebSocket:
            async def accept(self):
                return None

            async def send_text(self, data: str):
                sent_events.append(("text", json.loads(data)))
                # Push another packet mid-send while ws_audio yields; must NOT be dropped/stalled
                if len(sent_events) == 1:
                    sess.packet_history.append(("bytes", b"RIFF_AUDIO_CHUNK"))
                    sess.packet_event.set()

            async def send_bytes(self, data: bytes):
                sent_events.append(("bytes", data))

        async def _run():
            async def _producer():
                await real_sleep(0.015)
                sess.packet_history.append(("text", json.dumps({"type": "chunk_meta", "text": "Hello"})))
                sess.packet_event.set()
                await real_sleep(0.020)
                sess.is_done = True
                sess.packet_history.append(("text", json.dumps({"type": "done"})))
                sess.packet_event.set()

            t0 = time.perf_counter()
            await asyncio.gather(
                tts_mod.ws_audio(_FakeWebSocket(), "ws-fast"),
                _producer(),
            )
            return (time.perf_counter() - t0) * 1000

        try:
            elapsed_ms = asyncio.run(_run())
        finally:
            tts_mod.active_sessions.pop("ws-fast", None)

        assert [evt[0] for evt in sent_events] == ["text", "bytes", "text"]
        assert sent_events[0][1]["type"] == "chunk_meta"
        assert sent_events[1][1] == b"RIFF_AUDIO_CHUNK"
        assert sent_events[2][1]["type"] == "done"
        # Should finish right after the ~35ms producer + 5ms grace, well below a 200ms stall
        assert elapsed_ms < 150.0
