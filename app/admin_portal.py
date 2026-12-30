"""
admin_portal.py — Dedicated Standalone Admin Portal for Ticket Resolution,
Incremental KB + Vector DB Publishing, Unified Log Analytics, and Phone Inspection.

Launch:
    streamlit run app/admin_portal.py --server.port 8502
"""
from __future__ import annotations

import hmac
import json
import sys
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DATA_DIR, INDEX_DIR, PROJECT_ROOT
from app.helpdesk_store import HelpdeskStore
from app.index_status import check_index_freshness, load_index_info
from app.kb_updater import ADMIN_KB_FILENAME, KnowledgeBaseUpdater
from app.operator_dashboard import (
    compute_unified_analytics,
    load_call_log_sessions,
    render_phone_call_inspector,
)
from app.public_config import admin_portal_password
from app.theme import (
    inject_theme,
    nav_label,
    render_brand,
    render_footer,
    render_lead,
    render_status_badge,
    render_welcome,
)

KB_CATEGORIES = (
    "general",
    "academics",
    "admissions",
    "fees",
    "hostel",
    "placements",
    "faculty",
    "campus_facilities",
)


def _db_path() -> Path:
    return PROJECT_ROOT / "logs" / "helpdesk.db"


def _call_log_dir() -> Path:
    return PROJECT_ROOT / "logs" / "phone_calls"


def _load_index_health() -> dict[str, Any]:
    index_path = INDEX_DIR / "faiss.index"
    metadata_path = INDEX_DIR / "metadata.json"
    info = load_index_info(INDEX_DIR / "index_info.json")
    freshness = check_index_freshness(info, DATA_DIR)

    total_chunks = 0
    admin_chunks = 0
    if metadata_path.exists():
        try:
            meta = json.loads(metadata_path.read_text(encoding="utf-8"))
            if isinstance(meta, list):
                total_chunks = len(meta)
                admin_chunks = sum(
                    1 for item in meta if item.get("source_document") == ADMIN_KB_FILENAME
                )
        except Exception:
            pass

    if not total_chunks and isinstance(info.get("stats"), dict):
        total_chunks = int(info["stats"].get("total_chunks") or 0)

    ready = index_path.exists() and metadata_path.exists()
    return {
        "ready": ready,
        "total_chunks": total_chunks,
        "admin_chunks": admin_chunks,
        "info": info,
        "freshness": freshness,
    }


def _set_flash(kind: str, message: str) -> None:
    st.session_state["admin_flash"] = (kind, message)


def _render_flash() -> None:
    flash = st.session_state.pop("admin_flash", None)
    if not flash:
        return
    kind, message = flash
    if kind == "success":
        st.success(message)
    elif kind == "warning":
        st.warning(message)
    else:
        st.error(message)


def _render_login() -> None:
    render_welcome(
        "🛡️ IIIT-NR Admin Portal",
        "Sign in to resolve unanswered user tickets, publish verified answers directly "
        "into the Knowledge Base &amp; FAISS Vector Database, and inspect web &amp; phone logs.",
    )
    expected_pw = admin_portal_password()
    _, center, _ = st.columns([1, 1.4, 1])
    with center:
        with st.container(border=True):
            st.subheader("Administrator Sign In")
            with st.form("admin_login_form"):
                entered_pw = st.text_input("Admin Password", type="password")
                submitted = st.form_submit_button(
                    "Sign In", type="primary", use_container_width=True
                )
            if submitted:
                if hmac.compare_digest(
                    entered_pw.encode("utf-8"), expected_pw.encode("utf-8")
                ):
                    st.session_state["admin_authenticated"] = True
                    st.rerun()
                else:
                    st.error("Invalid administrator password.")
            if expected_pw == "admin123":
                st.caption(
                    "Using default dev password (`admin123`). Set `ADMIN_PORTAL_PASSWORD` "
                    "in `.streamlit/secrets.toml` or environment variables for production."
                )


def _render_ticket_queue(store: HelpdeskStore, kb_updater: KnowledgeBaseUpdater) -> None:
    st.header("🎫 Ticket Queue & Knowledge Base Publisher")
    render_lead(
        "Every unanswered web or phone question automatically raises a ticket here. "
        "Repeat identical questions increment the Ask Count so you can prioritize high-demand gaps."
    )
    _render_flash()

    all_tickets = store.list_tickets(status="all", limit=500)
    open_tickets = [t for t in all_tickets if t.get("status") == "open"]
    resolved_tickets = [t for t in all_tickets if t.get("status") == "resolved"]
    dismissed_tickets = [t for t in all_tickets if t.get("status") == "dismissed"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Open Tickets", len(open_tickets))
    m2.metric("Total Open Asks", sum(int(t.get("ask_count") or 1) for t in open_tickets))
    m3.metric(
        "Resolved & Added to KB",
        sum(1 for t in resolved_tickets if t.get("kb_published")),
    )
    m4.metric("Dismissed", len(dismissed_tickets))

    f1, f2, f3, f4 = st.columns([1.1, 1.0, 1.2, 1.7])
    with f1:
        status_filter = st.selectbox("Status", ["Open", "Resolved", "Dismissed", "All"], index=0)
    with f2:
        channel_filter = st.selectbox("Channel", ["All", "Web", "Phone"], index=0)
    with f3:
        sort_choice = st.selectbox(
            "Sort By", ["Most Asked", "Most Recent", "Oldest"], index=0
        )
    with f4:
        search_q = st.text_input(
            "Search tickets", placeholder="Filter by question, answer, caller, or #ID..."
        ).strip().lower()

    sort_map = {
        "Most Asked": "most_asked",
        "Most Recent": "newest",
        "Oldest": "oldest",
    }
    filtered = store.list_tickets(
        status=status_filter.lower(),
        channel=channel_filter.lower(),
        sort_by=sort_map[sort_choice],
        limit=300,
    )
    if search_q:
        filtered = [
            tk for tk in filtered
            if search_q in (tk.get("unresolved_query") or "").lower()
            or search_q in (tk.get("admin_answer") or "").lower()
            or search_q in (tk.get("caller_label") or "").lower()
            or search_q in (tk.get("call_id") or "").lower()
            or search_q in f"#{tk.get('ticket_id')}"
        ]

    if not filtered:
        st.info("No tickets match the current filter.")
        return

    st.caption(f"Showing {len(filtered)} ticket(s)")
    for tk in filtered:
        tid = int(tk["ticket_id"])
        status = (tk.get("status") or "open").lower()
        ask_count = int(tk.get("ask_count") or 1)
        channel = (tk.get("channel") or "phone").lower()
        channel_badge = "🌐 WEB" if channel == "web" else "📞 PHONE"
        status_badge = {
            "open": "🟡 OPEN",
            "resolved": "🟢 RESOLVED",
            "dismissed": "⚪ DISMISSED",
        }.get(status, status.upper())

        with st.container(border=True):
            hdr_l, hdr_r = st.columns([4, 1.2])
            with hdr_l:
                st.markdown(
                    f"**Ticket #{tid}** · {status_badge} · {channel_badge} · "
                    f"Lang: `{tk.get('language') or '-'}` · Reason: `{tk.get('reason') or '-'}`"
                )
            with hdr_r:
                st.markdown(
                    f"<div style='text-align:right;font-weight:700;color:#B4761A;'>"
                    f"🔥 Asked {ask_count}×</div>",
                    unsafe_allow_html=True,
                )

            st.markdown(f"**User Question:** {tk.get('unresolved_query') or '-'}")
            st.caption(
                f"Created: {tk.get('created_at') or '-'} · "
                f"Last Asked: {tk.get('last_asked_at') or tk.get('created_at') or '-'} · "
                f"Session/Call: `{tk.get('call_id') or '-'}` · "
                f"Caller: `{tk.get('caller_label') or '-'}`"
                + (f" · Detail: `{tk.get('refusal_detail')}`" if tk.get("refusal_detail") else "")
            )

            if status == "open":
                existing_cat = tk.get("kb_category") or "general"
                cat_idx = KB_CATEGORIES.index(existing_cat) if existing_cat in KB_CATEGORIES else 0
                c_q, c_cat = st.columns([3, 1])
                with c_q:
                    canon_q = st.text_input(
                        "Canonical Question / KB Title",
                        value=tk.get("unresolved_query") or "",
                        key=f"tk_q_{tid}",
                    )
                with c_cat:
                    category = st.selectbox(
                        "Category",
                        options=list(KB_CATEGORIES),
                        index=cat_idx,
                        key=f"tk_cat_{tid}",
                    )
                admin_ans = st.text_area(
                    "Admin Answer (will be added to Knowledge Base & Vector DB)",
                    value=tk.get("admin_answer") or "",
                    height=110,
                    placeholder="Write the verified official answer...",
                    key=f"tk_ans_{tid}",
                )

                b1, b2, b3 = st.columns([2.2, 1.3, 1.0])
                with b1:
                    if st.button(
                        "✅ Save & Add to KB + Vector DB",
                        type="primary",
                        key=f"tk_pub_{tid}",
                        use_container_width=True,
                    ):
                        if not canon_q.strip() or not admin_ans.strip():
                            st.error("Both Question and Answer are required to publish to KB.")
                        else:
                            entry_id = tk.get("kb_entry_id") or f"ticket_{tid}"
                            try:
                                with st.spinner("Updating Knowledge Base and FAISS vector index..."):
                                    pub = kb_updater.publish_entry(
                                        entry_id=entry_id,
                                        question=canon_q,
                                        answer=admin_ans,
                                        category=category,
                                        ticket_id=tid,
                                    )
                                    store.resolve_ticket_with_answer(
                                        tid,
                                        admin_answer=admin_ans,
                                        kb_category=category,
                                        kb_entry_id=pub.entry_id,
                                        kb_published=True,
                                        canonical_question=canon_q,
                                    )
                                _set_flash(
                                    "success",
                                    f"Ticket #{tid} resolved and added to KB + Vector DB "
                                    f"({pub.mode}, {pub.total_chunks} total vectors).",
                                )
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Failed publishing to KB/Vector DB: {exc}")
                with b2:
                    if st.button(
                        "Resolve (No KB)",
                        key=f"tk_res_{tid}",
                        use_container_width=True,
                    ):
                        store.resolve_ticket_with_answer(
                            tid,
                            admin_answer=admin_ans,
                            kb_category=category,
                            kb_entry_id=tk.get("kb_entry_id") or "",
                            kb_published=bool(tk.get("kb_published")),
                            canonical_question=canon_q,
                        )
                        _set_flash("success", f"Ticket #{tid} marked as resolved.")
                        st.rerun()
                with b3:
                    if st.button(
                        "Dismiss",
                        key=f"tk_dis_{tid}",
                        use_container_width=True,
                    ):
                        store.update_ticket_status(tid, "dismissed")
                        _set_flash("warning", f"Ticket #{tid} dismissed.")
                        st.rerun()
            else:
                if tk.get("admin_answer"):
                    st.info(f"**Admin Answer:** {tk['admin_answer']}")
                kb_state = (
                    f"📚 Published in KB & Vector DB (`{tk.get('kb_entry_id')}`)"
                    if tk.get("kb_published")
                    else "Not published to KB"
                )
                st.caption(f"{kb_state} · Resolved At: {tk.get('resolved_at') or '-'}")

                col_edit, col_reopen = st.columns([3, 1])
                with col_reopen:
                    if st.button("🔄 Reopen", key=f"tk_reopen_{tid}", use_container_width=True):
                        store.update_ticket_status(tid, "open")
                        _set_flash("warning", f"Ticket #{tid} reopened.")
                        st.rerun()
                if status == "resolved":
                    with col_edit:
                        with st.expander("✏️ Edit Answer & Re-publish to KB", expanded=False):
                            existing_cat = tk.get("kb_category") or "general"
                            cat_idx = KB_CATEGORIES.index(existing_cat) if existing_cat in KB_CATEGORIES else 0
                            edit_q = st.text_input(
                                "Question / Title",
                                value=tk.get("unresolved_query") or "",
                                key=f"tk_eq_{tid}",
                            )
                            edit_cat = st.selectbox(
                                "Category",
                                options=list(KB_CATEGORIES),
                                index=cat_idx,
                                key=f"tk_ecat_{tid}",
                            )
                            edit_ans = st.text_area(
                                "Answer",
                                value=tk.get("admin_answer") or "",
                                height=100,
                                key=f"tk_eans_{tid}",
                            )
                            if st.button(
                                "Update & Re-publish to Vector DB",
                                type="primary",
                                key=f"tk_repub_{tid}",
                            ):
                                if not edit_q.strip() or not edit_ans.strip():
                                    st.error("Both Question and Answer are required.")
                                else:
                                    entry_id = tk.get("kb_entry_id") or f"ticket_{tid}"
                                    try:
                                        with st.spinner("Updating KB & re-vectorizing..."):
                                            pub = kb_updater.publish_entry(
                                                entry_id=entry_id,
                                                question=edit_q,
                                                answer=edit_ans,
                                                category=edit_cat,
                                                ticket_id=tid,
                                            )
                                            store.resolve_ticket_with_answer(
                                                tid,
                                                admin_answer=edit_ans,
                                                kb_category=edit_cat,
                                                kb_entry_id=pub.entry_id,
                                                kb_published=True,
                                                canonical_question=edit_q,
                                            )
                                        _set_flash(
                                            "success",
                                            f"Updated Ticket #{tid} in KB & Vector DB ({pub.total_chunks} total vectors).",
                                        )
                                        st.rerun()
                                    except Exception as exc:
                                        st.error(f"Update failed: {exc}")


def _render_log_analytics(store: HelpdeskStore) -> None:
    st.header("📊 Unified Log Analytics (Web & Phone)")
    render_lead(
        "Cross-channel query performance, refusal rates, latency, language breakdown, "
        "and recurring knowledge gaps."
    )

    query_logs = store.list_query_logs(limit=2000)
    sessions = load_call_log_sessions(_call_log_dir(), limit=200)
    tickets = store.list_tickets(status="all", limit=500)
    analytics = compute_unified_analytics(query_logs, sessions, tickets)

    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    r1c1.metric("Total Queries", analytics["total_queries"])
    r1c2.metric(
        "Web / Phone Split",
        f"{analytics['web_queries']} / {analytics['phone_queries']}",
    )
    r1c3.metric("Answer Rate", f"{analytics['answer_rate']:.0%}")
    r1c4.metric("Refusal Rate", f"{analytics['refusal_rate']:.0%}")

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    r2c1.metric("FAQ Hit Rate", f"{analytics['faq_hit_rate']:.0%}")
    r2c2.metric(
        "Avg Retrieval Latency",
        f"{analytics['avg_retrieve_ms']:.0f} ms" if analytics["avg_retrieve_ms"] is not None else "-",
    )
    r2c3.metric(
        "Avg Phone 1st Audio",
        f"{analytics['avg_first_audio_ms']:.0f} ms" if analytics["avg_first_audio_ms"] is not None else "-",
    )
    r2c4.metric(
        "Open Tickets (Asks)",
        f"{analytics['open_tickets']} ({analytics['open_ticket_asks']})",
    )

    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Daily Query Volume (Answered vs Refused)")
        if analytics["daily_counts"]:
            df_daily = pd.DataFrame(analytics["daily_counts"]).set_index("date")
            st.bar_chart(df_daily[["answered", "refused"]])
        else:
            st.info("No timestamped query data recorded yet.")

    with c_right:
        st.subheader("Language & Channel Distribution")
        if analytics["by_language"]:
            df_lang = pd.DataFrame(
                [{"Language": k, "Queries": v} for k, v in sorted(analytics["by_language"].items())]
            ).set_index("Language")
            st.bar_chart(df_lang)
        else:
            st.info("No language statistics available yet.")

    c_ch, c_rs = st.columns(2)
    with c_ch:
        st.subheader("Channel Breakdown")
        if analytics["by_channel"]:
            st.dataframe(
                pd.DataFrame(
                    [{"Channel": k, "Queries": v} for k, v in analytics["by_channel"].items()]
                ),
                hide_index=True,
                width="stretch",
            )
        else:
            st.caption("No channel data yet.")
    with c_rs:
        st.subheader("Refusal Reasons")
        if analytics["by_reason"]:
            st.dataframe(
                pd.DataFrame(
                    [{"Reason": k, "Count": v} for k, v in analytics["by_reason"].items()]
                ),
                hide_index=True,
                width="stretch",
            )
        else:
            st.caption("No refusals recorded.")

    st.subheader("🔥 Top Unanswered Questions (by Ask Count)")
    if analytics["top_unanswered"]:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Ticket #": row["ticket_id"],
                        "Ask Count": row["ask_count"],
                        "Status": row["status"],
                        "Channel": row["channel"],
                        "Language": row["language"],
                        "Question": row["query"],
                        "Last Asked": row["last_asked_at"],
                    }
                    for row in analytics["top_unanswered"]
                ]
            ),
            hide_index=True,
            width="stretch",
        )
    else:
        st.info("No unanswered questions logged yet.")

    st.subheader("📋 Recent Query Logs")
    if not query_logs:
        st.info("Web and new phone query logs will appear here automatically.")
        return

    lf1, lf2, lf3 = st.columns([1, 1, 2])
    with lf1:
        log_ch = st.selectbox("Filter Channel", ["All", "web", "phone"], key="log_ch_filter")
    with lf2:
        log_status = st.selectbox("Filter Outcome", ["All", "Answered", "Refused"], key="log_st_filter")
    with lf3:
        log_search = st.text_input("Search Query Logs", key="log_q_search").strip().lower()

    filtered_logs = query_logs
    if log_ch != "All":
        filtered_logs = [r for r in filtered_logs if (r.get("channel") or "").lower() == log_ch]
    if log_status == "Answered":
        filtered_logs = [r for r in filtered_logs if r.get("answered")]
    elif log_status == "Refused":
        filtered_logs = [r for r in filtered_logs if r.get("refused")]
    if log_search:
        filtered_logs = [
            r for r in filtered_logs
            if log_search in (r.get("query") or "").lower()
            or log_search in (r.get("response") or "").lower()
        ]

    df_logs = pd.DataFrame(
        [
            {
                "Time": r.get("created_at"),
                "Channel": r.get("channel"),
                "Language": r.get("language"),
                "Outcome": "Refused" if r.get("refused") else "Answered",
                "FAQ Hit": "✅" if r.get("faq_cache_hit") else "",
                "Retrieve (ms)": r.get("retrieve_ms"),
                "Top Score": round(r["top_dense_score"], 3) if r.get("top_dense_score") is not None else None,
                "Ticket #": r.get("ticket_id"),
                "Query": r.get("query"),
                "Refusal Reason": r.get("refusal_reason"),
            }
            for r in filtered_logs
        ]
    )
    st.dataframe(df_logs, hide_index=True, width="stretch")
    st.download_button(
        "⬇️ Download Query Logs (CSV)",
        data=df_logs.to_csv(index=False).encode("utf-8"),
        file_name="iiitnr_query_logs.csv",
        mime="text/csv",
    )


def _render_kb_manager(store: HelpdeskStore, kb_updater: KnowledgeBaseUpdater) -> None:
    st.header("📚 Knowledge Base & Vector Database Manager")
    render_lead(
        "Manage admin-verified entries in `data/general/admin_verified_qa.md` and keep "
        "`index/faiss.index` and `index/metadata.json` synchronized in real time."
    )
    _render_flash()

    health = _load_index_health()
    freshness = health["freshness"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Vector Store Status", "Ready" if health["ready"] else "Missing")
    k2.metric("Total Vectors (FAISS)", f"{health['total_chunks']:,}")
    k3.metric("Admin KB Chunks", health["admin_chunks"])
    k4.metric(
        "Index Freshness",
        "Up to Date" if (freshness.has_info and not freshness.is_stale) else "Needs Attention",
    )
    if freshness.has_info and freshness.is_stale:
        st.warning("\n\n".join(f"- {m}" for m in freshness.messages()))

    with st.expander("➕ Add New Q&A Directly to Knowledge Base + Vector DB", expanded=False):
        with st.form("manual_kb_add_form"):
            new_q = st.text_input("Question / Topic")
            new_cat = st.selectbox("Category", options=list(KB_CATEGORIES))
            new_a = st.text_area("Verified Answer", height=120)
            submitted = st.form_submit_button("Add to KB & Vector DB", type="primary")
        if submitted:
            if not new_q.strip() or not new_a.strip():
                st.error("Both Question and Answer are required.")
            else:
                try:
                    with st.spinner("Embedding and updating FAISS index..."):
                        res = kb_updater.publish_entry(
                            entry_id=f"manual_{uuid.uuid4().hex[:8]}",
                            question=new_q,
                            answer=new_a,
                            category=new_cat,
                            ticket_id=None,
                        )
                    _set_flash(
                        "success",
                        f"Added `{res.entry_id}` to KB & Vector DB ({res.mode}, {res.total_chunks} total vectors).",
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed adding entry: {exc}")

    entries = kb_updater.list_entries()
    st.subheader(f"Published Admin KB Entries ({len(entries)})")
    if not entries:
        st.info(
            "No admin-verified entries published yet. Resolve a ticket or add one above."
        )
        return

    kb_search = st.text_input("Filter KB entries", placeholder="Search question or answer...").strip().lower()
    if kb_search:
        entries = [
            e for e in entries
            if kb_search in e.question.lower()
            or kb_search in e.answer.lower()
            or kb_search in e.entry_id.lower()
        ]

    for entry in reversed(entries):
        with st.container(border=True):
            t_label = f"Ticket #{entry.ticket_id}" if entry.ticket_id is not None else "Manual Entry"
            st.markdown(
                f"**{entry.question}** · `{entry.entry_id}` · "
                f"Category: `{entry.category}` · {t_label}"
            )
            st.write(entry.answer)
            st.caption(f"Updated: {entry.updated_at or '-'}")

            col_e, col_d = st.columns([3.5, 1.2])
            with col_e:
                with st.expander("✏️ Edit & Re-vectorize", expanded=False):
                    cat_idx = KB_CATEGORIES.index(entry.category) if entry.category in KB_CATEGORIES else 0
                    eq = st.text_input("Question", value=entry.question, key=f"kb_q_{entry.entry_id}")
                    ecat = st.selectbox(
                        "Category",
                        options=list(KB_CATEGORIES),
                        index=cat_idx,
                        key=f"kb_cat_{entry.entry_id}",
                    )
                    ea = st.text_area("Answer", value=entry.answer, height=100, key=f"kb_a_{entry.entry_id}")
                    if st.button("Save Changes", type="primary", key=f"kb_save_{entry.entry_id}"):
                        if not eq.strip() or not ea.strip():
                            st.error("Both Question and Answer are required.")
                        else:
                            try:
                                with st.spinner("Updating KB & re-vectorizing..."):
                                    res = kb_updater.publish_entry(
                                        entry_id=entry.entry_id,
                                        question=eq,
                                        answer=ea,
                                        category=ecat,
                                        ticket_id=entry.ticket_id,
                                    )
                                    if entry.ticket_id is not None:
                                        store.update_ticket_kb_status(
                                            entry.ticket_id,
                                            kb_entry_id=entry.entry_id,
                                            kb_published=True,
                                            admin_answer=ea,
                                            kb_category=ecat,
                                        )
                                _set_flash(
                                    "success",
                                    f"Updated `{entry.entry_id}` ({res.total_chunks} total vectors).",
                                )
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Failed updating entry: {exc}")
            with col_d:
                if st.button(
                    "🗑️ Delete",
                    key=f"kb_del_{entry.entry_id}",
                    use_container_width=True,
                ):
                    try:
                        with st.spinner("Removing from KB & FAISS index..."):
                            res = kb_updater.remove_entry(entry.entry_id)
                            if entry.ticket_id is not None:
                                store.update_ticket_kb_status(
                                    entry.ticket_id,
                                    kb_entry_id="",
                                    kb_published=False,
                                )
                        _set_flash(
                            "warning",
                            f"Removed `{entry.entry_id}` from KB & Vector DB ({res.total_chunks} total vectors).",
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Failed deleting entry: {exc}")


def main() -> None:
    st.set_page_config(
        page_title="IIIT-NR Admin Portal",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme()

    if not st.session_state.get("admin_authenticated", False):
        _render_login()
        render_footer("IIIT-NR Admin Portal · Knowledge Base & Helpdesk")
        return

    store = HelpdeskStore(_db_path())
    kb_updater = KnowledgeBaseUpdater(DATA_DIR, INDEX_DIR)
    health = _load_index_health()
    open_tickets = store.list_tickets(status="open", limit=500)
    open_asks = sum(int(t.get("ask_count") or 1) for t in open_tickets)

    with st.sidebar:
        render_brand("IIIT-NR Admin Portal", "Tickets, KB & Analytics", mark="🛡️")

        nav_label("Admin Navigation")
        page = st.radio(
            "Admin Navigation",
            [
                "🎫 Ticket Queue & KB Publisher",
                "📊 Log Analytics",
                "📚 Knowledge Base Manager",
                "📞 Phone Call Inspector",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        nav_label("System Status")
        if health["ready"]:
            freshness = health["freshness"]
            stale_tag = " (Stale)" if (freshness.has_info and freshness.is_stale) else ""
            render_status_badge(
                "Vector Store",
                f"● Active{stale_tag} · {health['total_chunks']:,} Chunks",
                online=not (freshness.has_info and freshness.is_stale),
            )
        else:
            render_status_badge("Vector Store", "● Index Not Ready", online=False)

        render_status_badge(
            "Helpdesk Queue",
            f"● {len(open_tickets)} Open · {open_asks} Asks",
            online=True,
        )

        st.divider()
        c_ref, c_out = st.columns(2)
        with c_ref:
            if st.button("🔄 Refresh", use_container_width=True):
                st.rerun()
        with c_out:
            if st.button("🚪 Sign Out", use_container_width=True):
                st.session_state["admin_authenticated"] = False
                st.rerun()

    if page == "🎫 Ticket Queue & KB Publisher":
        _render_ticket_queue(store, kb_updater)
    elif page == "📊 Log Analytics":
        _render_log_analytics(store)
    elif page == "📚 Knowledge Base Manager":
        _render_kb_manager(store, kb_updater)
    else:
        render_phone_call_inspector(_call_log_dir(), _db_path())

    st.divider()
    render_footer("IIIT-NR Admin Portal · Knowledge Base & Helpdesk")


if __name__ == "__main__":
    main()
