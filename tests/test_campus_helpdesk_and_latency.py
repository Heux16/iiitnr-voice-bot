"""Unit tests for latency optimizations, entity normalizer, FAQ cache, and campus helpdesk features."""
from __future__ import annotations

import asyncio
import io
import json
import threading
from pathlib import Path

import faiss
import numpy as np
import soundfile as sf

from app import config as app_config
from app import llm_client
from app.config import RetrievalConfig
from app.entity_normalizer import mentions_faculty_name, normalize_query_for_retrieval
from app.faq_cache import SemanticFaqCache
from app.helpdesk_store import HelpdeskStore, build_call_summary_text
from app.lexical_index import LexicalIndex
from app.operator_dashboard import compute_dashboard_kpis, load_call_log_sessions
from app.retrieval import HybridRetriever
from app.voice_pipeline import VoicePipeline, VoiceTurnStats
from phone_bridge.call_controller import CallController, detect_escalation_request
from phone_bridge.config import BridgeConfig
from phone_bridge.stt_client import SttEvent


def _dummy_wav(seconds: float = 0.05, rate: int = 22050) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(seconds * rate), dtype=np.float32), rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class _FakeCapture:
    def __init__(self) -> None:
        self.queue: asyncio.Queue[bytes] = asyncio.Queue()

    def drain(self) -> None:
        pass

    def start_recording(self, _path: Path) -> None:
        pass

    def stop_recording(self) -> None:
        pass


class _FakePlayer:
    def __init__(self) -> None:
        self.enqueued: list[bytes] = []
        self.stopped_count = 0
        self._playing = False

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def ms_since_started(self) -> float:
        return 1000.0

    @property
    def ms_since_stopped(self) -> float:
        return 1000.0

    def enqueue_wav(self, wav_bytes: bytes) -> float:
        self.enqueued.append(wav_bytes)
        return 0.05

    def stop_now(self) -> None:
        self.stopped_count += 1
        self._playing = False

    async def wait_until_drained(self, timeout: float | None = None) -> bool:
        return True


class _FakeTts:
    def __init__(self) -> None:
        self.texts: list[str] = []
        self._wav = _dummy_wav()

    async def synthesize(self, text: str, *, voice: str | None = None) -> bytes | None:
        self.texts.append(text)
        return self._wav


class _FakeStt:
    def __init__(self, scripted_events: list[tuple[float, SttEvent]]) -> None:
        self._scripted = scripted_events
        self.locked_languages: list[str] = []

    async def connect(self) -> None:
        pass

    async def send_audio(self, _frame: bytes) -> None:
        pass

    async def set_language(self, stt_lang: str) -> None:
        self.locked_languages.append(stt_lang)

    async def events(self):
        for delay, ev in self._scripted:
            await asyncio.sleep(delay)
            yield ev

    async def close(self) -> None:
        pass


def test_entity_normalizer_repairs_phonetic_warps_and_faculty():
    assert "Santosh Kumar" in normalize_query_for_retrieval("दोक्टर संतोष कमारह कौन से विषय पढ़ाते हैं?")
    assert "Dr. Santosh Kumar at IIIT Naya Raipur" in normalize_query_for_retrieval(
        "What is the current position of Dr. Santos Kumar at IIIT Naya Raipur?"
    )
    assert "फॉर्म भरना" in normalize_query_for_retrieval("प्रवेश, को जिता है कोई फॉम मेरना हो का?")
    assert "फीस कितनी" in normalize_query_for_retrieval("College की फीस के दनी है?")
    assert "IIIT" in normalize_query_for_retrieval("ट्रिपल आईटी नया रायपुर कहाँ है?")
    assert "IIIT नया रायपुर मे कितने हॉस्टल हैं" == normalize_query_for_retrieval(
        "रेपलइटी नया राई पूर मे कितने होस्टेल्स हैं"
    )
    assert "डॉक्टर Santosh Kumar" in normalize_query_for_retrieval("डौक्टर संतोस कुमार कौन है")
    assert "छत्तीसगढ़" in normalize_query_for_retrieval("ठस गड़ के बच्चों के लिये कितना अरकयन हे")
    assert "आरक्षण" in normalize_query_for_retrieval("ठस गड़ के बच्चों के लिये कितना अरकयन हे")
    assert "छात्रवृत्ति" in normalize_query_for_retrieval("का किया स्कालरसिप अबलेबल है")
    norm_cg_dist = normalize_query_for_retrieval("पालेज हर, R.A.P.U.R. ले कत्ना दूर है.")
    assert "कॉलेज" in norm_cg_dist and "रायपुर" in norm_cg_dist and "कतेक" in norm_cg_dist
    assert "हॉस्टल" in normalize_query_for_retrieval("होस्टल की फीस क्या है?")
    assert mentions_faculty_name("दोक्टर संतोष कमारह कौन से विषय पढ़ाते हैं?") is True
    assert mentions_faculty_name("Dr. Abhishek Sharma research area") is True
    assert mentions_faculty_name("बीटेक सीएसई की फीस कितनी है?") is False


def test_faq_cache_hits_and_guards():
    def _toy_embed(texts):
        vecs = []
        for t in texts:
            tl = t.lower()
            if "hospital" in tl or "medical" in tl or "हॉस्पिटल" in tl or "अस्पताल" in tl:
                vecs.append([0.0, 0.0, 0.0, 0.99, 0.0, 0.0, 0.0])  # must match medical_facilities, never location
            elif "dispensary" in tl or "डिस्पेंसरी" in tl:
                vecs.append([0.0, 0.0, 0.0, 0.0, 0.0, 0.99, 0.0])  # close to programs axis if unguarded
            elif "application" in tl or "form fee" in tl or "आवेदन" in tl or "एप्लीकेशन" in tl:
                vecs.append([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
            elif ("b.tech" in tl or "btech" in tl or "बीटेक" in tl or "college" in tl or "कितनी फीस" in tl) and ("fee" in tl or "fees" in tl or "फीस" in tl):
                vecs.append([0.99, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0])
            elif ("m.tech" in tl or "mtech" in tl or "एमटेक" in tl) and ("fee" in tl or "fees" in tl or "फीस" in tl):
                vecs.append([0.99, 0.14, 0.0, 0.0, 0.0, 0.0, 0.0])  # semantically close to B.Tech fees; blocked_keywords must stop it
            elif "hostel" in tl or "हॉस्टल" in tl or "छात्रावास" in tl:
                vecs.append([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            elif "library" in tl or "पुस्तकालय" in tl:
                vecs.append([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
            elif "located" in tl or "address" in tl or "helpline" in tl or "कहाँ" in tl:
                vecs.append([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
            elif "programs" in tl or "courses" in tl or "कोर्स" in tl or "प्रोग्राम" in tl or "पढ़ाई" in tl or "पढाई" in tl:
                vecs.append([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        return vecs

    cache = SemanticFaqCache(embed_fn=_toy_embed, faq_threshold=0.75, runtime_threshold=0.90, max_runtime_entries=2)
    cache.warm_up()

    # Exact & semantic hits across English, Hindi, Chhattisgarhi
    hit_en = cache.lookup("What is the B.Tech fee structure at IIIT Naya Raipur?", "english")
    assert hit_en is not None and hit_en.faq_id == "btech_fees" and "ninety thousand" in hit_en.answer

    hit_hi = cache.lookup("बीटेक में फीस कितनी लगेगी भाई?", "hindi")
    assert hit_hi is not None and hit_hi.faq_id == "btech_fees" and "नब्बे हज़ार" in hit_hi.answer

    hit_college_fee = cache.lookup("College की फीस कितनी है?", "hindi")
    assert hit_college_fee is not None and hit_college_fee.faq_id == "btech_fees" and "नब्बे हज़ार" in hit_college_fee.answer

    hit_iiit_fee = cache.lookup("IIIT नया रायपुर में कितनी फीस लगती है?", "hindi")
    assert hit_iiit_fee is not None and hit_iiit_fee.faq_id == "btech_fees"

    hit_padhai = cache.lookup("IIIT नया रायपुर में कौन-कौन सी पढ़ाई उपलब्ध है?", "hindi")
    assert hit_padhai is not None and hit_padhai.faq_id == "programs_offered"

    non_prog = cache.lookup("पढ़ाई के अलावा कॉलेज में क्या है?", "hindi")
    assert non_prog is None or non_prog.faq_id != "programs_offered"

    hit_hosp = cache.lookup("IIIT-Naya Raipur के सबसे पासवल हॉस्पिटल का क्या नाम है?", "hindi")
    assert hit_hosp is not None and hit_hosp.faq_id == "medical_facilities"
    assert "एम्स" in hit_hosp.answer and "बालाजी" in hit_hosp.answer

    # Campus dispensary with CSE DSAI ECE must never falsely hit programs_offered
    disp_hit = cache.lookup("K.Tech CSE DSAI ECE नया रायपुर केंपस के अंदर dispensary है.", "hindi")
    assert disp_hit is None or disp_hit.faq_id != "programs_offered"

    hit_cg = cache.lookup("हॉस्टल के फीस कतेक हे अउ मेस चार्ज कतेक लगही?", "chhattisgarhi")
    assert hit_cg is not None and hit_cg.faq_id == "hostel_mess_fees"

    # Blocked-keyword guard: M.Tech fees must NOT hit B.Tech fees
    assert cache.lookup("What is the M.Tech fee structure?", "english") is None

    # Faculty guard: faculty queries must bypass FAQ cache
    assert cache.lookup("Dr. Santosh Kumar B.Tech fees", "english") is None

    # Follow-up guard: referential query with assistant history bypasses FAQ cache
    hist = [{"role": "user", "content": "Tell me about B.Tech"}, {"role": "assistant", "content": "It is 4 years."}]
    assert cache.lookup("What is its fee?", "english", chat_history=hist) is None

    # Runtime cache store + lookup + LRU eviction
    cache.put_runtime("What are library timings?", "english", "The library is open from morning to evening.")
    rt_hit = cache.lookup("Tell me library opening hours", "english")
    assert rt_hit is not None and rt_hit.source == "runtime" and "library" in rt_hit.answer


def test_voice_pipeline_uses_faq_cache_and_skips_retriever():
    class _ExplodingRetriever:
        def retrieve(self, *args, **kwargs):
            raise AssertionError("Retriever must not run on FAQ cache hit")

    def _toy_embed(texts):
        return [[1.0, 0.0] for _ in texts]

    cache = SemanticFaqCache(embed_fn=_toy_embed)
    pipeline = VoicePipeline(
        retriever=_ExplodingRetriever(),
        llm_stream_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("LLM must not run on FAQ hit")),
        faq_cache=cache,
        enable_faq_cache=True,
    )
    stats = VoiceTurnStats(query="बीटेक की फीस कितनी है?")
    sentences = list(pipeline.stream_answer("बीटेक की फीस कितनी है?", stats_out=stats))

    assert stats.faq_cache_hit is True
    assert stats.detected_language == "hindi"
    assert len(sentences) >= 2
    assert "नब्बे हज़ार" in stats.full_text


def test_retrieval_skips_turn2_indic_rewrite_and_calibrates_e5_threshold(monkeypatch):
    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.index_dir = Path("index")
    retriever.config = RetrievalConfig()
    retriever.index_info = {
        "embedding": {"model": "BAAI/bge-m3", "dimension": 1024},
        "embedding_task_type": "RETRIEVAL_DOCUMENT",
    }
    retriever.metadata = [
        {
            "chunk_index": 0,
            "text": "Dr. Santosh Kumar is Associate Professor in CSE at IIIT Naya Raipur.",
            "page_numbers": [1],
            "section_title": "Faculty Profile",
            "heading_path": ["FACULTY", "Santosh Kumar"],
            "source_document": "santosh_kumar.md",
        },
        {
            "chunk_index": 1,
            "text": "CMIT Fellowship eligibility requires 6.5 CPI.",
            "page_numbers": [2],
            "section_title": "Eligibility",
            "heading_path": ["CMIT", "Eligibility"],
            "source_document": "mtech_dsai_cmit_fellowship_2026.md",
        },
    ]
    idx = faiss.IndexFlatIP(3)
    idx.add(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32))
    retriever.index = idx
    retriever.lexical_index = LexicalIndex.from_metadata(retriever.metadata)

    rewrite_calls = []
    monkeypatch.setattr(
        "app.query_rewriter.rewrite_query",
        lambda q, h, **kw: rewrite_calls.append(q) or "What is the position of Dr. Santos Kumar at IIIT Naya Raipur?",
    )
    history = [
        {"role": "user", "content": "B.Tech CSE fees?"},
        {"role": "assistant", "content": "Tuition fee is 90000."},
    ]

    # 1) Turn-2+ standalone Hindi question (including 'के बारे में') with BGE-M3 score 0.62 (>= 0.52) skips rewrite
    monkeypatch.setattr(llm_client, "get_query_embedding", lambda q, **kw: [0.62, 0.0, 0.785])
    out_t2 = retriever.retrieve("दोक्टर संतोष कमारह के बारे में बता सकते हो?", chat_history=history)
    assert out_t2.refused is False
    assert out_t2.was_rewritten is False
    assert rewrite_calls == []
    assert "Santosh Kumar" in out_t2.effective_query

    # 2) BGE-M3 calibrated threshold (0.52) rejects 0.42 when no lexical pass
    monkeypatch.setattr(llm_client, "get_query_embedding", lambda q, **kw: [0.42, 0.0, 0.908])
    out_oos = retriever.retrieve("भारत के प्रधानमंत्री कौन हैं?", chat_history=history)
    assert out_oos.refused is True
    assert app_config.LOCAL_DENSE_THRESHOLD == 0.52
    assert out_oos.gate["dense_threshold"] == 0.52
    assert out_oos.gate["dense_threshold"] == app_config.LOCAL_DENSE_THRESHOLD

    # 3) Turn-2+ referential query MUST trigger rewrite AND normalize warped entity after rewrite
    monkeypatch.setattr(llm_client, "get_query_embedding", lambda q, **kw: [0.0, 0.65, 0.760])
    out_ref = retriever.retrieve("इसके लिए क्या योग्यता है?", chat_history=history)
    assert len(rewrite_calls) == 1
    assert out_ref.was_rewritten is True
    assert "Dr. Santosh Kumar at IIIT Naya Raipur" in out_ref.effective_query

    # 4) Generic English campus query below dense threshold triggers adaptive rescue rewrite
    rewrite_calls.clear()
    monkeypatch.setattr(
        "app.query_rewriter.rewrite_query",
        lambda q, h, **kw: rewrite_calls.append(q) or "Where is IIIT Naya Raipur campus located?",
    )
    monkeypatch.setattr(
        llm_client,
        "get_query_embedding",
        lambda q, **kw: [0.75, 0.0, 0.661] if "IIIT Naya Raipur" in q else [0.42, 0.0, 0.908],
    )
    out_en_rescue = retriever.retrieve("How far is the college campus from the main city?", chat_history=None)
    assert len(rewrite_calls) == 1
    assert out_en_rescue.was_rewritten is True
    assert out_en_rescue.refused is False


def test_helpdesk_store_and_operator_dashboard(tmp_path):
    db_path = tmp_path / "helpdesk.db"
    store = HelpdeskStore(db_path)

    tid1 = store.create_ticket(
        call_id="call-1",
        caller_label="Aakash",
        language="hindi",
        reason="caller_requested_human",
        unresolved_query="अधिकारी से बात कराओ",
    )
    tid2 = store.create_ticket(
        call_id="call-2",
        caller_label="Priya",
        language="english",
        reason="repeated_refusal",
        unresolved_query="Unknown syllabus change",
    )
    assert len(store.list_tickets(status="open")) == 2
    assert store.update_ticket_status(tid1, "resolved") is True
    assert len(store.list_tickets(status="open")) == 1
    assert len(store.list_tickets(status="resolved")) == 1
    assert store.list_tickets(status="resolved")[0]["ticket_id"] == tid1
    assert store.list_tickets(status="open")[0]["ticket_id"] == tid2

    summary = build_call_summary_text(["B.Tech fees", "Hostel"], ["Unknown item"], "english", True)
    assert "Language: english" in summary and "Escalated:" in summary

    store.save_call_summary(
        call_id="call-1",
        caller_label="Aakash",
        started_at="2026-12-12T10:00:00",
        ended_at="2026-12-12T10:01:00",
        duration_s=60.0,
        turns=2,
        primary_language="hindi",
        locked_language="hindi",
        topics=["बीटेक फीस"],
        refused_queries=[],
        escalated=True,
        faq_hits=1,
        avg_first_audio_ms=420.5,
        log_jsonl_path="call1.jsonl",
        wav_path="call1_caller.wav",
    )
    summaries = store.list_call_summaries()
    assert len(summaries) == 1
    assert summaries[0]["escalated"] is True
    assert summaries[0]["faq_hits"] == 1

    # Write one active and one ended JSONL call log + wav
    log_dir = tmp_path / "phone_calls"
    log_dir.mkdir()
    (log_dir / "20261212_100000_c1.jsonl").write_text(
        "\n".join([
            json.dumps({"event": "call_start", "call_id": "c1", "caller": "A", "ts": "2026-12-12T10:00:00"}),
            json.dumps({"event": "turn", "call_id": "c1", "turn_id": 1, "language": "hindi", "language_locked": "hindi", "faq_cache_hit": True, "refused": False, "retrieve_ms": 12.0, "first_audio_ms": 300.0}),
            json.dumps({"event": "call_end", "call_id": "c1", "duration_s": 12.0, "turns": 1, "ts": "2026-12-12T10:00:12"}),
        ]),
        encoding="utf-8",
    )
    (log_dir / "20261212_100000_c1_caller.wav").write_bytes(_dummy_wav())
    (log_dir / "20261212_100500_c2.jsonl").write_text(
        "\n".join([
            json.dumps({"event": "call_start", "call_id": "c2", "caller": "B", "ts": "2026-12-12T10:05:00"}),
            json.dumps({"event": "turn", "call_id": "c2", "turn_id": 1, "language": "english", "faq_cache_hit": False, "refused": True, "retrieve_ms": 100.0, "first_audio_ms": 900.0}),
        ]),
        encoding="utf-8",
    )

    sessions = load_call_log_sessions(log_dir)
    assert len(sessions) == 2
    assert sessions[0]["call_id"] == "c2" and sessions[0]["status"] == "active"
    assert sessions[1]["call_id"] == "c1" and sessions[1]["status"] == "ended"
    assert sessions[1]["wav_path"] is not None

    kpis = compute_dashboard_kpis(sessions, store.list_tickets("all"))
    assert kpis["total_calls"] == 2
    assert kpis["active_calls"] == 1
    assert kpis["open_tickets"] == 1
    assert kpis["avg_first_audio_ms"] == 600.0
    assert kpis["faq_hit_rate"] == 0.5


def test_call_controller_escalation_and_post_call_summary(tmp_path):
    assert detect_escalation_request("I want to talk to an officer") is True
    assert detect_escalation_request("Please schedule a callback") is True
    assert detect_escalation_request("अधिकारी से बात कराओ") is True
    assert detect_escalation_request("कॉल बैक करवा दीजिए") is True
    assert detect_escalation_request("अधिकारी ले गोठ करवाव") is True
    assert detect_escalation_request("Where is the academic office?") is False

    class _RefusingPipeline:
        def stream_answer(
            self,
            query: str,
            chat_history=None,
            *,
            lang_hint=None,
            session_lang=None,
            phone_mode=True,
            cancel_event: threading.Event | None = None,
            stats_out: VoiceTurnStats | None = None,
        ):
            refusal = "Sorry, I do not have that."
            if stats_out:
                stats_out.detected_language = "english"
                stats_out.refused = True
                stats_out.full_text = refusal
            yield refusal

    db_path = tmp_path / "helpdesk.db"
    store = HelpdeskStore(db_path)
    cfg = BridgeConfig(
        log_dir=tmp_path,
        helpdesk_db_path=db_path,
        record_calls_wav=False,
        filler_delay_s=5.0,
        reprompt_silence_s=30.0,
        auto_escalate_refusal_streak=2,
    )

    # 1) Explicit escalation + post-call summary
    tts1 = _FakeTts()
    script1 = [
        (0.05, SttEvent(type="final", session_id="esc1", text="Please schedule a callback with staff", confidence=0.9, utterance_id=1, detected_language="en")),
        (0.15, SttEvent(type="final", session_id="esc1", text="bye", confidence=0.9, utterance_id=2, detected_language="en")),
    ]
    ctrl1 = CallController(
        cfg,
        _RefusingPipeline(),
        _FakeCapture(),
        _FakePlayer(),
        tts1,
        stt_factory=lambda _sid: _FakeStt(script1),
        helpdesk_store=store,
    )
    asyncio.run(ctrl1.run_call("esc1", asyncio.Event(), caller_label="Caller One"))

    tickets1 = store.list_tickets("open")
    assert any(t["call_id"] == "esc1" and t["reason"] == "caller_requested_human" for t in tickets1)
    assert cfg.escalation_reply_english in tts1.texts
    summaries = store.list_call_summaries()
    assert any(s["call_id"] == "esc1" and s["escalated"] is True for s in summaries)

    # 2) Auto-escalation after 2 consecutive refusals
    tts2 = _FakeTts()
    script2 = [
        (0.05, SttEvent(type="final", session_id="esc2", text="What is the canteen pizza price?", confidence=0.9, utterance_id=1, detected_language="en")),
        (0.20, SttEvent(type="final", session_id="esc2", text="What is the bus route to Bilaspur?", confidence=0.9, utterance_id=2, detected_language="en")),
        (0.35, SttEvent(type="final", session_id="esc2", text="bye", confidence=0.9, utterance_id=3, detected_language="en")),
    ]
    ctrl2 = CallController(
        cfg,
        _RefusingPipeline(),
        _FakeCapture(),
        _FakePlayer(),
        tts2,
        stt_factory=lambda _sid: _FakeStt(script2),
        helpdesk_store=store,
    )
    asyncio.run(ctrl2.run_call("esc2", asyncio.Event(), caller_label="Caller Two"))

    tickets2 = store.list_tickets("open")
    assert any(t["call_id"] == "esc2" and t["reason"] == "repeated_refusal" for t in tickets2)
    assert cfg.escalation_reply_english in tts2.texts
