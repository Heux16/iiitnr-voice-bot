"""
helpdesk_store.py — SQLite persistence for post-call summaries, callback/unanswered
tickets (with deduplicated ask counts), and unified query logs.

Stores structured metadata for every phone call, logs web and phone queries for
analytics, and tracks open/resolved/dismissed tickets raised automatically when
the AI cannot answer or when a caller explicitly escalates.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any


def normalize_ticket_query(query: str) -> str:
    """Normalize a question for deduplicating open tickets across channels/punctuation."""
    cleaned = re.sub(r"[^\w\u0900-\u097F\s]", " ", (query or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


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
    """Thread-safe SQLite store for `call_summaries`, `callback_tickets`, and `query_logs`."""

    _TICKET_MIGRATIONS: tuple[tuple[str, str], ...] = (
        ("channel", "TEXT DEFAULT 'phone'"),
        ("normalized_query", "TEXT DEFAULT ''"),
        ("ask_count", "INTEGER DEFAULT 1"),
        ("last_asked_at", "TEXT DEFAULT ''"),
        ("refusal_detail", "TEXT DEFAULT ''"),
        ("admin_answer", "TEXT DEFAULT ''"),
        ("kb_category", "TEXT DEFAULT 'general'"),
        ("kb_entry_id", "TEXT DEFAULT ''"),
        ("kb_published", "INTEGER DEFAULT 0"),
        ("kb_published_at", "TEXT DEFAULT ''"),
        ("resolved_at", "TEXT DEFAULT ''"),
        ("resolved_by", "TEXT DEFAULT ''"),
    )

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
                        status TEXT,
                        channel TEXT DEFAULT 'phone',
                        normalized_query TEXT DEFAULT '',
                        ask_count INTEGER DEFAULT 1,
                        last_asked_at TEXT DEFAULT '',
                        refusal_detail TEXT DEFAULT '',
                        admin_answer TEXT DEFAULT '',
                        kb_category TEXT DEFAULT 'general',
                        kb_entry_id TEXT DEFAULT '',
                        kb_published INTEGER DEFAULT 0,
                        kb_published_at TEXT DEFAULT '',
                        resolved_at TEXT DEFAULT '',
                        resolved_by TEXT DEFAULT ''
                    )
                    """
                )

                existing_cols = {
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(callback_tickets)").fetchall()
                }
                for col_name, col_def in self._TICKET_MIGRATIONS:
                    if col_name not in existing_cols:
                        conn.execute(
                            f"ALTER TABLE callback_tickets ADD COLUMN {col_name} {col_def}"
                        )

                # Backfill legacy rows with clean defaults without overwriting existing data.
                conn.execute(
                    "UPDATE callback_tickets SET ask_count = 1 WHERE ask_count IS NULL"
                )
                conn.execute(
                    "UPDATE callback_tickets SET channel = 'phone' "
                    "WHERE channel IS NULL OR channel = ''"
                )
                conn.execute(
                    "UPDATE callback_tickets SET last_asked_at = COALESCE(created_at, '') "
                    "WHERE last_asked_at IS NULL OR last_asked_at = ''"
                )
                missing_norm = conn.execute(
                    "SELECT ticket_id, unresolved_query FROM callback_tickets "
                    "WHERE normalized_query IS NULL OR normalized_query = ''"
                ).fetchall()
                for row in missing_norm:
                    norm_q = normalize_ticket_query(row["unresolved_query"] or "")
                    if norm_q:
                        conn.execute(
                            "UPDATE callback_tickets SET normalized_query = ? WHERE ticket_id = ?",
                            (norm_q, int(row["ticket_id"])),
                        )

                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS query_logs (
                        log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        created_at TEXT,
                        channel TEXT,
                        session_id TEXT,
                        query TEXT,
                        effective_query TEXT,
                        response TEXT,
                        language TEXT,
                        answered INTEGER,
                        refused INTEGER,
                        refusal_reason TEXT,
                        faq_cache_hit INTEGER,
                        retrieve_ms REAL,
                        total_ms REAL,
                        top_dense_score REAL,
                        ticket_id INTEGER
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

    @staticmethod
    def _ticket_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["ask_count"] = int(item.get("ask_count") or 1)
        item["kb_published"] = bool(item.get("kb_published"))
        item["channel"] = item.get("channel") or "phone"
        return item

    def create_ticket(
        self,
        *,
        call_id: str,
        caller_label: str = "",
        language: str = "hindi",
        reason: str = "caller_requested_human",
        unresolved_query: str = "",
        contact_note: str = "",
        channel: str = "phone",
        refusal_detail: str = "",
    ) -> int:
        created_at = datetime.now().isoformat(timespec="seconds")
        clean_query = (unresolved_query or "").strip()
        norm_q = normalize_ticket_query(clean_query)
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO callback_tickets (
                        created_at, call_id, caller_label, language,
                        reason, unresolved_query, contact_note, status,
                        channel, normalized_query, ask_count, last_asked_at,
                        refusal_detail, kb_published
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?, ?, 1, ?, ?, 0)
                    """,
                    (
                        created_at,
                        call_id,
                        caller_label,
                        language,
                        reason,
                        clean_query,
                        contact_note,
                        channel,
                        norm_q,
                        created_at,
                        refusal_detail,
                    ),
                )
                conn.commit()
                return int(cur.lastrowid)
            finally:
                conn.close()

    def raise_or_increment_ticket(
        self,
        *,
        query: str,
        channel: str = "web",
        call_id: str = "",
        caller_label: str = "",
        language: str = "english",
        reason: str = "oos_unanswered",
        refusal_detail: str = "",
        contact_note: str = "",
    ) -> tuple[int, bool, int]:
        """Raise an open ticket for an unanswered query, or increment `ask_count` if an open match exists."""
        now = datetime.now().isoformat(timespec="seconds")
        clean_query = (query or "").strip()
        norm_q = normalize_ticket_query(clean_query)
        with self._lock:
            conn = self._connect()
            try:
                if norm_q:
                    existing = conn.execute(
                        """
                        SELECT ticket_id, ask_count, refusal_detail
                        FROM callback_tickets
                        WHERE status = 'open' AND normalized_query = ?
                        ORDER BY ticket_id DESC
                        LIMIT 1
                        """,
                        (norm_q,),
                    ).fetchone()
                    if existing is not None:
                        ticket_id = int(existing["ticket_id"])
                        new_count = int(existing["ask_count"] or 1) + 1
                        detail = refusal_detail or (existing["refusal_detail"] or "")
                        conn.execute(
                            """
                            UPDATE callback_tickets
                            SET ask_count = ?, last_asked_at = ?, refusal_detail = ?
                            WHERE ticket_id = ?
                            """,
                            (new_count, now, detail, ticket_id),
                        )
                        conn.commit()
                        return ticket_id, False, new_count

                cur = conn.execute(
                    """
                    INSERT INTO callback_tickets (
                        created_at, call_id, caller_label, language,
                        reason, unresolved_query, contact_note, status,
                        channel, normalized_query, ask_count, last_asked_at,
                        refusal_detail, kb_published
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?, ?, 1, ?, ?, 0)
                    """,
                    (
                        now,
                        call_id,
                        caller_label,
                        language,
                        reason,
                        clean_query,
                        contact_note,
                        channel,
                        norm_q,
                        now,
                        refusal_detail,
                    ),
                )
                conn.commit()
                return int(cur.lastrowid), True, 1
            finally:
                conn.close()

    def get_ticket(self, ticket_id: int) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM callback_tickets WHERE ticket_id = ?",
                    (int(ticket_id),),
                ).fetchone()
            finally:
                conn.close()
        return self._ticket_row_to_dict(row) if row is not None else None

    def list_tickets(
        self,
        status: str | None = None,
        limit: int = 100,
        *,
        channel: str | None = None,
        sort_by: str = "newest",
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []

        if status and status.lower() != "all":
            clauses.append("status = ?")
            params.append(status.lower())
        if channel and channel.lower() != "all":
            clauses.append("COALESCE(channel, 'phone') = ?")
            params.append(channel.lower())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        if sort_by == "most_asked":
            order_sql = (
                "ORDER BY COALESCE(ask_count, 1) DESC, "
                "COALESCE(NULLIF(last_asked_at, ''), created_at) DESC, ticket_id DESC"
            )
        elif sort_by == "oldest":
            order_sql = "ORDER BY ticket_id ASC"
        else:
            order_sql = "ORDER BY ticket_id DESC"

        params.append(max(1, int(limit)))
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    f"SELECT * FROM callback_tickets {where_sql} {order_sql} LIMIT ?",
                    params,
                ).fetchall()
            finally:
                conn.close()
        return [self._ticket_row_to_dict(row) for row in rows]

    def update_ticket_status(self, ticket_id: int, status: str) -> bool:
        norm_status = (status or "").strip().lower()
        if norm_status not in ("open", "resolved", "dismissed"):
            raise ValueError(f"Unsupported ticket status: {status!r}")
        resolved_at = (
            datetime.now().isoformat(timespec="seconds")
            if norm_status in ("resolved", "dismissed")
            else ""
        )
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "UPDATE callback_tickets SET status = ?, resolved_at = ? WHERE ticket_id = ?",
                    (norm_status, resolved_at, int(ticket_id)),
                )
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    def resolve_ticket_with_answer(
        self,
        ticket_id: int,
        *,
        admin_answer: str,
        kb_category: str = "general",
        kb_entry_id: str = "",
        kb_published: bool = False,
        resolved_by: str = "admin",
        canonical_question: str | None = None,
    ) -> bool:
        now = datetime.now().isoformat(timespec="seconds")
        kb_pub_at = now if kb_published else ""
        clean_answer = (admin_answer or "").strip()
        clean_question = canonical_question.strip() if canonical_question else None

        with self._lock:
            conn = self._connect()
            try:
                if clean_question:
                    cur = conn.execute(
                        """
                        UPDATE callback_tickets
                        SET status = 'resolved',
                            admin_answer = ?,
                            kb_category = ?,
                            kb_entry_id = ?,
                            kb_published = ?,
                            kb_published_at = ?,
                            resolved_at = ?,
                            resolved_by = ?,
                            unresolved_query = ?,
                            normalized_query = ?
                        WHERE ticket_id = ?
                        """,
                        (
                            clean_answer,
                            kb_category,
                            kb_entry_id,
                            1 if kb_published else 0,
                            kb_pub_at,
                            now,
                            resolved_by,
                            clean_question,
                            normalize_ticket_query(clean_question),
                            int(ticket_id),
                        ),
                    )
                else:
                    cur = conn.execute(
                        """
                        UPDATE callback_tickets
                        SET status = 'resolved',
                            admin_answer = ?,
                            kb_category = ?,
                            kb_entry_id = ?,
                            kb_published = ?,
                            kb_published_at = ?,
                            resolved_at = ?,
                            resolved_by = ?
                        WHERE ticket_id = ?
                        """,
                        (
                            clean_answer,
                            kb_category,
                            kb_entry_id,
                            1 if kb_published else 0,
                            kb_pub_at,
                            now,
                            resolved_by,
                            int(ticket_id),
                        ),
                    )
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    def update_ticket_kb_status(
        self,
        ticket_id: int,
        *,
        kb_entry_id: str,
        kb_published: bool,
        admin_answer: str | None = None,
        kb_category: str | None = None,
    ) -> bool:
        now = datetime.now().isoformat(timespec="seconds") if kb_published else ""
        sets = ["kb_entry_id = ?", "kb_published = ?", "kb_published_at = ?"]
        params: list[Any] = [kb_entry_id, 1 if kb_published else 0, now]
        if admin_answer is not None:
            sets.append("admin_answer = ?")
            params.append(admin_answer.strip())
        if kb_category is not None:
            sets.append("kb_category = ?")
            params.append(kb_category)
        params.append(int(ticket_id))

        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    f"UPDATE callback_tickets SET {', '.join(sets)} WHERE ticket_id = ?",
                    params,
                )
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    def log_query(
        self,
        *,
        channel: str,
        session_id: str,
        query: str,
        effective_query: str = "",
        response: str = "",
        language: str = "english",
        answered: bool = True,
        refused: bool = False,
        refusal_reason: str = "",
        faq_cache_hit: bool = False,
        retrieve_ms: float | None = None,
        total_ms: float | None = None,
        top_dense_score: float | None = None,
        ticket_id: int | None = None,
    ) -> int:
        created_at = datetime.now().isoformat(timespec="seconds")
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO query_logs (
                        created_at, channel, session_id, query, effective_query,
                        response, language, answered, refused, refusal_reason,
                        faq_cache_hit, retrieve_ms, total_ms, top_dense_score, ticket_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        created_at,
                        channel,
                        session_id,
                        query,
                        effective_query,
                        response,
                        language,
                        1 if answered else 0,
                        1 if refused else 0,
                        refusal_reason,
                        1 if faq_cache_hit else 0,
                        retrieve_ms,
                        total_ms,
                        top_dense_score,
                        ticket_id,
                    ),
                )
                conn.commit()
                return int(cur.lastrowid)
            finally:
                conn.close()

    def list_query_logs(
        self,
        limit: int = 500,
        channel: str | None = None,
    ) -> list[dict[str, Any]]:
        where_sql = ""
        params: list[Any] = []
        if channel and channel.lower() != "all":
            where_sql = "WHERE channel = ?"
            params.append(channel.lower())
        params.append(max(1, int(limit)))

        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    f"SELECT * FROM query_logs {where_sql} ORDER BY log_id DESC LIMIT ?",
                    params,
                ).fetchall()
            finally:
                conn.close()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["answered"] = bool(item.get("answered"))
            item["refused"] = bool(item.get("refused"))
            item["faq_cache_hit"] = bool(item.get("faq_cache_hit"))
            results.append(item)
        return results
