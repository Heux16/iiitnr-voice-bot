"""Unit tests for auto-ticketing with ask_count, KB+Vector DB updater, hot-reload, and Admin Portal analytics."""
from __future__ import annotations

import asyncio
import json
import pickle
import sqlite3
from pathlib import Path

import faiss
import numpy as np

from app import llm_client
from app.config import RetrievalConfig
from app.faq_cache import SemanticFaqCache
from app.helpdesk_store import HelpdeskStore, normalize_ticket_query
from app.index_status import check_index_freshness, file_sha256, load_index_info
from app.kb_updater import ADMIN_KB_FILENAME, KnowledgeBaseUpdater
from app.operator_dashboard import compute_unified_analytics
from app.public_config import admin_portal_password
from app.retrieval import HybridRetriever
from app.voice_pipeline import VoicePipeline, VoiceTurnStats
from ingestion.build_index import build_faiss_index, build_index_info, chunks_to_metadata, save_index
from ingestion.extract_markdown import extract_markdown_with_report
from phone_bridge.call_controller import CallController
from phone_bridge.config import BridgeConfig
from phone_bridge.stt_client import SttEvent
from tests.test_campus_helpdesk_and_latency import _FakeCapture, _FakePlayer, _FakeStt, _FakeTts


def _toy_3d_embed(texts: list[str]) -> list[list[float]]:
    vecs: list[list[float]] = []
    for t in texts:
        tl = (t or "").lower()
        if "gym" in tl or "fitness" in tl:
            vecs.append([0.0, 1.0, 0.0])
        elif "hostel" in tl or "fee" in tl:
            vecs.append([1.0, 0.0, 0.0])
        else:
            vecs.append([0.0, 0.0, 1.0])
    return vecs


def _build_mini_index(tmp_path: Path) -> tuple[Path, Path]:
    data_dir = tmp_path / "data"
    index_dir = tmp_path / "index"
    (data_dir / "general").mkdir(parents=True, exist_ok=True)
    base_md = data_dir / "general" / "base_doc.md"
    base_md.write_text(
        "# Base Campus Guide\n\n## Hostel Fees\n\nHostel fee is fifteen thousand rupees per semester.\n",
        encoding="utf-8",
    )
    chunks, report = extract_markdown_with_report(base_md, min_chunk_size=1)
    for idx, ch in enumerate(chunks):
        ch.chunk_index = idx
        ch.source_document = base_md.name

    embeddings = _toy_3d_embed([c.embed_text for c in chunks])
    index = build_faiss_index(embeddings)
    docs_meta = [{
        "name": base_md.name,
        "sha256": file_sha256(base_md),
        "size_bytes": base_md.stat().st_size,
        "pages_with_text": report.pages_with_text,
        "chunks": len(chunks),
        "extraction": {
            "lines_raw": report.lines_raw,
            "lines_kept": report.lines_kept,
            "dropped": {},
            "pages_empty_after_cleaning": [],
        },
    }]
    info = build_index_info(docs_meta, chunks, embedding_dimension=3, task_type="RETRIEVAL_DOCUMENT")
    info["embedding"]["model"] = "BAAI/bge-m3"
    save_index(index, chunks_to_metadata(chunks), info, index_dir)

    with (index_dir / "embedding_cache_BAAI_bge-m3.pkl").open("wb") as fh:
        pickle.dump({}, fh)
    return data_dir, index_dir


def test_helpdesk_store_legacy_migration_and_ask_counter(tmp_path: Path):
    db_path = tmp_path / "legacy_helpdesk.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE callback_tickets (
            ticket_id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            call_id TEXT,
            caller_label TEXT,
            language TEXT,
            reason TEXT,
            unresolved_query TEXT,
            contact_note TEXT,
            status TEXT
        )
        """
    )
    conn.execute(
        """
        INSERT INTO callback_tickets (
            created_at, call_id, caller_label, language, reason, unresolved_query, contact_note, status
        ) VALUES ('2026-12-13T10:00:00', 'c1', 'Legacy Caller', 'hindi', 'repeated_refusal', 'Legacy Query?', '', 'open')
        """
    )
    conn.commit()
    conn.close()

    store = HelpdeskStore(db_path)
    legacy_tickets = store.list_tickets(status="open")
    assert len(legacy_tickets) == 1
    assert legacy_tickets[0]["ask_count"] == 1
    assert legacy_tickets[0]["channel"] == "phone"
    assert legacy_tickets[0]["normalized_query"] == normalize_ticket_query("Legacy Query?")

    tid1, created1, count1 = store.raise_or_increment_ticket(
        query="What is the gym fee?",
        channel="web",
        call_id="web-1",
        caller_label="Web User",
        language="english",
        reason="oos_retrieval_refusal",
        refusal_detail="score below threshold",
    )
    assert created1 is True and count1 == 1

    tid2, created2, count2 = store.raise_or_increment_ticket(
        query="  what is the gym fee?! ",
        channel="web",
        call_id="web-2",
        caller_label="Web User",
        language="english",
        reason="oos_retrieval_refusal",
    )
    assert tid2 == tid1 and created2 is False and count2 == 2

    tid3, created3, count3 = store.raise_or_increment_ticket(
        query="What is the gym fee",
        channel="phone",
        call_id="call-9",
        caller_label="Caller 9",
        language="english",
        reason="oos_unanswered_phone",
    )
    assert tid3 == tid1 and created3 is False and count3 == 3

    ordered = store.list_tickets(status="open", sort_by="most_asked")
    assert ordered[0]["ticket_id"] == tid1
    assert ordered[0]["ask_count"] == 3

    assert store.resolve_ticket_with_answer(
        tid1,
        admin_answer="Gym access is free for students.",
        kb_category="campus_facilities",
        kb_entry_id=f"ticket_{tid1}",
        kb_published=True,
    ) is True
    resolved_row = store.get_ticket(tid1)
    assert resolved_row is not None
    assert resolved_row["status"] == "resolved"
    assert resolved_row["kb_published"] is True
    assert resolved_row["admin_answer"] == "Gym access is free for students."

    # Asking the same question after resolution raises a fresh open ticket.
    tid4, created4, count4 = store.raise_or_increment_ticket(
        query="What is the gym fee?",
        channel="web",
        call_id="web-3",
        language="english",
    )
    assert tid4 != tid1 and created4 is True and count4 == 1
    assert store.update_ticket_status(tid4, "dismissed") is True
    assert store.get_ticket(tid4)["status"] == "dismissed"


def test_query_logs_and_unified_analytics(tmp_path: Path):
    store = HelpdeskStore(tmp_path / "analytics.db")
    t_open, _, _ = store.raise_or_increment_ticket(
        query="What is the swimming pool timing?",
        channel="web",
        call_id="s1",
        language="english",
    )
    store.raise_or_increment_ticket(
        query="What is the swimming pool timing?",
        channel="web",
        call_id="s2",
        language="english",
    )

    store.log_query(
        channel="web",
        session_id="s1",
        query="What are B.Tech fees?",
        language="english",
        answered=True,
        refused=False,
        retrieve_ms=110.0,
        top_dense_score=0.81,
    )
    store.log_query(
        channel="web",
        session_id="s1",
        query="What is the swimming pool timing?",
        language="english",
        answered=False,
        refused=True,
        refusal_reason="oos_retrieval_refusal",
        retrieve_ms=90.0,
        top_dense_score=0.31,
        ticket_id=t_open,
    )
    store.log_query(
        channel="phone",
        session_id="call-new",
        query="Hostel fees?",
        language="hindi",
        answered=True,
        refused=False,
        faq_cache_hit=True,
        retrieve_ms=10.0,
    )

    call_sessions = [
        {
            "call_id": "call-new",  # already in query_logs -> must NOT double-count turns
            "started_at": "2026-12-30T10:00:00",
            "locked_language": "hindi",
            "turns": [
                {"turn_id": 1, "language": "hindi", "faq_cache_hit": True, "refused": False, "retrieve_ms": 10.0, "first_audio_ms": 400.0, "ts": "2026-12-30T10:00:05"},
            ],
        },
        {
            "call_id": "call-legacy",  # not in query_logs -> MUST be merged
            "started_at": "2026-12-29T09:00:00",
            "locked_language": "chhattisgarhi",
            "turns": [
                {"turn_id": 1, "language": "chhattisgarhi", "faq_cache_hit": False, "refused": True, "retrieve_ms": 190.0, "first_audio_ms": 600.0, "ts": "2026-12-29T09:00:10"},
            ],
        },
    ]

    analytics = compute_unified_analytics(
        store.list_query_logs(),
        call_sessions,
        store.list_tickets(status="all"),
    )
    assert analytics["total_queries"] == 4
    assert analytics["web_queries"] == 2
    assert analytics["phone_queries"] == 2
    assert analytics["answered_queries"] == 2
    assert analytics["refused_queries"] == 2
    assert analytics["open_tickets"] == 1
    assert analytics["open_ticket_asks"] == 2
    assert analytics["avg_first_audio_ms"] == 500.0
    assert analytics["avg_retrieve_ms"] == 100.0
    assert analytics["top_unanswered"][0]["ask_count"] == 2


def test_kb_updater_incremental_append_edit_delete_and_hot_reload(tmp_path: Path, monkeypatch):
    data_dir, index_dir = _build_mini_index(tmp_path)
    monkeypatch.setattr(
        llm_client,
        "get_query_embedding",
        lambda q, **kw: _toy_3d_embed([q])[0],
    )

    retriever = HybridRetriever(index_dir=index_dir, config=RetrievalConfig(use_query_rewrite=False))
    assert retriever.total_chunks == 1

    # Before publishing, gym question is refused.
    before_out = retriever.retrieve("What is the campus gym timing?")
    assert before_out.refused is True

    updater = KnowledgeBaseUpdater(data_dir=data_dir, index_dir=index_dir, embed_fn=_toy_3d_embed)
    res_add = updater.publish_entry(
        entry_id="ticket_1",
        question="What is the campus gym timing?",
        answer="The campus gymnasium is open daily from 6 AM to 9 PM.",
        category="campus_facilities",
        ticket_id=1,
    )
    assert res_add.mode == "incremental_append"
    assert res_add.chunks_added == 1
    assert res_add.total_chunks == 2
    assert (data_dir / "general" / ADMIN_KB_FILENAME).exists()

    entries = updater.list_entries()
    assert len(entries) == 1 and entries[0].ticket_id == 1

    info_after_add = load_index_info(index_dir / "index_info.json")
    freshness_add = check_index_freshness(info_after_add, data_dir)
    assert freshness_add.is_stale is False

    # Live hot-reload inside existing HybridRetriever instance (zero restart)
    after_out = retriever.retrieve("What is the campus gym timing?")
    assert after_out.refused is False
    assert retriever.total_chunks == 2
    assert "6 AM to 9 PM" in after_out.contexts[0].text
    assert "KB_ENTRY_START" not in after_out.contexts[0].text

    # Edit existing entry -> rebuilds admin portion without duplicating chunks
    res_edit = updater.publish_entry(
        entry_id="ticket_1",
        question="What is the campus gym timing?",
        answer="The campus gymnasium is open daily from 5 AM to 10 PM.",
        category="campus_facilities",
        ticket_id=1,
    )
    assert res_edit.mode == "rebuild"
    assert res_edit.total_chunks == 2

    edit_out = retriever.retrieve("What is the campus gym timing?")
    assert edit_out.refused is False
    assert retriever.total_chunks == 2
    assert "5 AM to 10 PM" in edit_out.contexts[0].text

    # Remove entry -> deletes from markdown and vector index cleanly
    res_del = updater.remove_entry("ticket_1")
    assert res_del.mode == "remove"
    assert res_del.total_chunks == 1
    assert updater.list_entries() == []

    info_after_del = load_index_info(index_dir / "index_info.json")
    freshness_del = check_index_freshness(info_after_del, data_dir)
    assert freshness_del.is_stale is False

    del_out = retriever.retrieve("What is the campus gym timing?")
    assert del_out.refused is True
    assert retriever.total_chunks == 1


def test_voice_pipeline_llm_refusal_and_call_controller_immediate_ticket(tmp_path: Path):
    class _FakeOutcome:
        def __init__(self, q: str) -> None:
            self.original_query = q
            self.effective_query = q
            self.was_rewritten = False
            self.refused = False
            self.contexts = []

    class _FakeRetriever:
        def reload_if_updated(self) -> bool:
            return False

        def retrieve(self, q: str, **_kw):
            return _FakeOutcome(q)

    def _faq_embed(texts: list[str]) -> list[list[float]]:
        return [
            [0.0, 1.0] if ("convocation" in t.lower() or "dress" in t.lower()) else [1.0, 0.0]
            for t in texts
        ]

    cache = SemanticFaqCache(embed_fn=_faq_embed)
    pipeline = VoicePipeline(
        retriever=_FakeRetriever(),
        llm_stream_fn=lambda *a, **k: iter(["I apologize, but this information was not found right now."]),
        faq_cache=cache,
        enable_faq_cache=True,
    )
    stats = VoiceTurnStats(query="What is the convocation dress code?")
    list(pipeline.stream_answer("What is the convocation dress code?", stats_out=stats))
    assert stats.faq_cache_hit is False
    assert stats.refused is True
    # Must NOT cache LLM refusals in runtime FAQ cache
    assert cache.lookup("What is the convocation dress code?", "english") is None

    # Now verify CallController raises an immediate ticket on Turn 1 refusal (without asking)
    class _RefusingPipeline:
        def stream_answer(self, query, chat_history=None, *, lang_hint=None, session_lang=None, phone_mode=True, cancel_event=None, stats_out=None):
            msg = "I am sorry, I do not have that information right now."
            if stats_out:
                stats_out.detected_language = "english"
                stats_out.refused = True
                stats_out.full_text = msg
            yield msg

    db_path = tmp_path / "phone_auto.db"
    store = HelpdeskStore(db_path)
    cfg = BridgeConfig(
        log_dir=tmp_path,
        helpdesk_db_path=db_path,
        record_calls_wav=False,
        filler_delay_s=5.0,
        reprompt_silence_s=30.0,
        auto_escalate_refusal_streak=2,
    )

    for cid in ("p1", "p2"):
        script = [
            (0.05, SttEvent(type="final", session_id=cid, text="What is the swimming pool timing?", confidence=0.9, utterance_id=1, detected_language="en")),
            (0.15, SttEvent(type="final", session_id=cid, text="bye", confidence=0.9, utterance_id=2, detected_language="en")),
        ]
        ctrl = CallController(
            cfg,
            _RefusingPipeline(),
            _FakeCapture(),
            _FakePlayer(),
            _FakeTts(),
            stt_factory=lambda _sid, s=script: _FakeStt(s),
            helpdesk_store=store,
        )
        asyncio.run(ctrl.run_call(cid, asyncio.Event(), caller_label=f"Caller {cid}"))

    tickets = store.list_tickets(status="open")
    assert len(tickets) == 1
    assert tickets[0]["reason"] == "oos_unanswered_phone"
    assert tickets[0]["ask_count"] == 2
    logs = store.list_query_logs(channel="phone")
    assert len(logs) == 2 and all(r["refused"] for r in logs)


def test_admin_portal_import_and_password(monkeypatch):
    import app.admin_portal  # noqa: F401

    monkeypatch.delenv("ADMIN_PORTAL_PASSWORD", raising=False)
    assert admin_portal_password() == "admin123"
    monkeypatch.setenv("ADMIN_PORTAL_PASSWORD", "super-secret-99")
    assert admin_portal_password() == "super-secret-99"
