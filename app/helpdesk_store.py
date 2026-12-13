"""
helpdesk_store.py — SQLite persistence for post-call summaries and callback/escalation tickets.

Stores structured metadata for every phone call and tracks open/resolved callback
requests raised explicitly by callers or triggered automatically on repeated refusals.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any


def build_call_summary_text(
    topics: list[str],
    refused_queries: list[str],
    language: str,
    escalated: bool,
) -> str:
    """Create a concise human-readable summary of a completed phone call."""
    clean_topics = [t.strip() for t in topics if t and t.strip()]
    clean_refused = [r.strip() for r in refused_queries if r and r.strip()]

    parts: list[str] = [f"Language: {language or 'unknown'}."]
    if clean_topics:
        preview = "; ".join(clean_topics[:3])
        if len(clean_topics) > 3:
            preview += f" (+{len(clean_topics) - 3} more)"
        parts.append(f"Topics ({len(clean_topics)}): {preview}.")
    else:
        parts.append("No substantive questions recorded.")

    if clean_refused:
        parts.append(f"Unresolved/Refused ({len(clean_refused)}): {'; '.join(clean_refused[:2])}.")
    if escalated:
        parts.append("Escalated: callback ticket logged.")
    return " ".join(parts)


class HelpdeskStore:
    """Thread-safe SQLite store for `call_summaries` and `callback_tickets`."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS call_summaries (
                        call_id TEXT PRIMARY KEY,
                        caller_label TEXT,
                        started_at TEXT,
                        ended_at TEXT,
                        duration_s REAL,
                        turns INTEGER,
                        primary_language TEXT,
                        locked_language TEXT,
                        topics_json TEXT,
                        refused_queries_json TEXT,
                        escalated INTEGER,
                        faq_hits INTEGER,
                        avg_first_audio_ms REAL,
                        log_jsonl_path TEXT,
                        wav_path TEXT,
                        summary_text TEXT
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS callback_tickets (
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
                conn.commit()
            finally:
                conn.close()

    @staticmethod
    def build_call_summary_text(
        topics: list[str],
        refused_queries: list[str],
        language: str,
        escalated: bool,
    ) -> str:
        return build_call_summary_text(topics, refused_queries, language, escalated)

    def save_call_summary(
        self,
        *,
        call_id: str,
        caller_label: str = "",
        started_at: str = "",
        ended_at: str = "",
        duration_s: float = 0.0,
        turns: int = 0,
        primary_language: str = "hindi",
        locked_language: str | None = None,
        topics: list[str] | None = None,
        refused_queries: list[str] | None = None,
        escalated: bool = False,
        faq_hits: int = 0,
        avg_first_audio_ms: float | None = None,
        log_jsonl_path: str = "",
        wav_path: str = "",
        summary_text: str | None = None,
    ) -> None:
        topic_list = list(topics or [])
        refused_list = list(refused_queries or [])
        summary = summary_text or build_call_summary_text(
            topic_list, refused_list, primary_language, escalated
        )
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO call_summaries (
                        call_id, caller_label, started_at, ended_at, duration_s,
                        turns, primary_language, locked_language, topics_json,
                        refused_queries_json, escalated, faq_hits, avg_first_audio_ms,
                        log_jsonl_path, wav_path, summary_text
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        call_id,
                        caller_label,
                        started_at,
                        ended_at,
                        float(duration_s),
                        int(turns),
                        primary_language,
                        locked_language,
                        json.dumps(topic_list, ensure_ascii=False),
                        json.dumps(refused_list, ensure_ascii=False),
                        1 if escalated else 0,
                        int(faq_hits),
                        avg_first_audio_ms,
                        str(log_jsonl_path),
                        str(wav_path),
                        summary,
                    ),
                )
                conn.commit()
            finally:
                conn.close()

    def list_call_summaries(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT * FROM call_summaries
                    ORDER BY started_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (max(1, int(limit)),),
                ).fetchall()
            finally:
                conn.close()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["topics"] = json.loads(item.pop("topics_json") or "[]")
            except json.JSONDecodeError:
                item["topics"] = []
            try:
                item["refused_queries"] = json.loads(item.pop("refused_queries_json") or "[]")
            except json.JSONDecodeError:
                item["refused_queries"] = []
            item["escalated"] = bool(item.get("escalated"))
            results.append(item)
        return results

    def create_ticket(
        self,
        *,
        call_id: str,
        caller_label: str = "",
        language: str = "hindi",
        reason: str = "caller_requested_human",
        unresolved_query: str = "",
        contact_note: str = "",
    ) -> int:
        created_at = datetime.now().isoformat(timespec="seconds")
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO callback_tickets (
                        created_at, call_id, caller_label, language,
                        reason, unresolved_query, contact_note, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'open')
                    """,
                    (
                        created_at,
                        call_id,
                        caller_label,
                        language,
                        reason,
                        unresolved_query,
                        contact_note,
                    ),
                )
                conn.commit()
                return int(cur.lastrowid)
            finally:
                conn.close()

    def list_tickets(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                if status and status.lower() != "all":
                    rows = conn.execute(
                        """
                        SELECT * FROM callback_tickets
                        WHERE status = ?
                        ORDER BY ticket_id DESC
                        LIMIT ?
                        """,
                        (status.lower(), max(1, int(limit))),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT * FROM callback_tickets
                        ORDER BY ticket_id DESC
                        LIMIT ?
                        """,
                        (max(1, int(limit)),),
                    ).fetchall()
            finally:
                conn.close()
        return [dict(row) for row in rows]

    def update_ticket_status(self, ticket_id: int, status: str) -> bool:
        norm_status = (status or "").strip().lower()
        if norm_status not in ("open", "resolved"):
            raise ValueError(f"Unsupported ticket status: {status!r}")
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "UPDATE callback_tickets SET status = ? WHERE ticket_id = ?",
                    (norm_status, int(ticket_id)),
                )
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()
