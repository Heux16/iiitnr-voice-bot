"""Unit tests for app/voice_pipeline.py (Streamlit-free RAG + sentence streaming)."""
from __future__ import annotations

import threading
from types import SimpleNamespace

from app.retrieval import RetrievalOutcome, RetrievalResult
from app.voice_pipeline import SentenceChunker, VoicePipeline, VoiceTurnStats, clean_spoken_sentence


def _make_chunk(text: str = "BTech CSE annual fee is one lakh rupees.") -> RetrievalResult:
    return RetrievalResult(
        chunk_index=1,
        text=text,
        page_numbers=[5],
        section_title="Fee Structure",
        source_document="btech_admission_brochure_2026.md",
        dense_score=0.85,
        lexical_score=0.7,
        fusion_score=0.03,
        rerank_score=None,
    )


class _StubRetriever:
    def __init__(self, refused: bool = False) -> None:
        self._refused = refused

    def retrieve(self, query: str, config=None, chat_history=None) -> RetrievalOutcome:
        return RetrievalOutcome(
            original_query=query,
            effective_query=query,
            was_rewritten=False,
            contexts=[] if self._refused else [_make_chunk()],
            refused=self._refused,
            refusal_reason="low_score" if self._refused else None,
        )


def test_clean_spoken_sentence_strips_citations_and_markdown():
    raw = "**बीटेक सीएसई** की फीस एक लाख रुपये है।\n📄 Source: Page 5 — Fee Structure"
    assert clean_spoken_sentence(raw) == "बीटेक सीएसई की फीस एक लाख रुपये है।"
    assert clean_spoken_sentence("📄 Source: Page 12 — Admission") == ""


def test_sentence_chunker_emits_first_clause_and_sentences():
    chunker = SentenceChunker()
    out = []
    tokens = [
        "आई आई आई टी नया रायपुर में बीटेक फीस, ",
        "लगभग एक लाख रुपये प्रति वर्ष है। ",
        "हॉस्टल की सुविधा भी उपलब्ध है।",
    ]
    for tok in tokens:
        out.extend(chunker.feed(tok))
    out.extend(chunker.flush())

    assert len(out) == 3
    assert out[0].endswith(",")
    assert "एक लाख रुपये" in out[1]
    assert "हॉस्टल" in out[2]


def test_voice_pipeline_streams_and_strips_citations():
    def fake_llm(_prompt, system_instruction=""):
        assert "LIVE PHONE CALL RULES" in system_instruction
        yield "बीटेक सीएसई की सालाना फीस एक लाख रुपये है। "
        yield "अधिक जानकारी वेबसाइट पर है।\n"
        yield "📄 Source: Page 5 — Fee Structure"

    pipeline = VoicePipeline(retriever=_StubRetriever(refused=False), llm_stream_fn=fake_llm)
    stats = VoiceTurnStats(query="बीटेक सीएसई की फीस कितनी है?")
    sentences = list(pipeline.stream_answer("बीटेक सीएसई की फीस कितनी है?", stats_out=stats))

    assert len(sentences) == 2
    assert all("Source:" not in s for s in sentences)
    assert stats.refused is False
    assert stats.detected_language == "hindi"
    assert stats.first_sentence_ms is not None


def test_voice_pipeline_phone_refusal_is_spoken_and_clean():
    pipeline = VoicePipeline(retriever=_StubRetriever(refused=True))
    stats = VoiceTurnStats(query="आज मौसम कैसा है?")
    sentences = list(pipeline.stream_answer("आज मौसम कैसा है?", phone_mode=True, stats_out=stats))

    assert stats.refused is True
    assert len(sentences) == 1
    assert "\n-" not in sentences[0]


def test_voice_pipeline_respects_cancel_event():
    cancel = threading.Event()

    def slow_llm(_prompt, system_instruction=""):
        yield "पहला वाक्य यहाँ पूरा होता है। "
        cancel.set()
        yield "दूसरा वाक्य नहीं आना चाहिए।"

    pipeline = VoicePipeline(retriever=_StubRetriever(refused=False), llm_stream_fn=slow_llm)
    stats = VoiceTurnStats(query="फीस कितनी है?")
    sentences = list(pipeline.stream_answer("फीस कितनी है?", cancel_event=cancel, stats_out=stats))

    assert stats.cancelled is True
    assert len(sentences) == 1
    assert "पहला वाक्य" in sentences[0]
