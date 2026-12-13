"""
operator_dashboard.py — Live Phone Monitor, Call Inspector, and Callback Ticket Dashboard.

Provides Streamlit-free JSONL log parsing and KPI aggregation helpers alongside
the Operator-only Streamlit dashboard view.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from app.helpdesk_store import HelpdeskStore


def load_call_log_sessions(log_dir: Path | str, limit: int = 30) -> list[dict[str, Any]]:
    """Parse per-call JSONL logs newest-first into structured session summaries."""
    directory = Path(log_dir)
    if not directory.exists():
        return []

    jsonl_files = sorted(directory.glob("*.jsonl"), key=lambda p: p.name, reverse=True)
    sessions: list[dict[str, Any]] = []

    for path in jsonl_files[: max(1, int(limit))]:
        turns: list[dict[str, Any]] = []
        low_conf_events: list[dict[str, Any]] = []
        language_switches: list[dict[str, Any]] = []
        escalations: list[dict[str, Any]] = []
        call_start: dict[str, Any] | None = None
        call_end: dict[str, Any] | None = None

        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue

        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            ev_type = rec.get("event")
            if ev_type == "call_start":
                call_start = rec
            elif ev_type == "call_end":
                call_end = rec
            elif ev_type == "turn":
                turns.append(rec)
            elif ev_type == "stt_dropped_low_conf":
                low_conf_events.append(rec)
            elif ev_type == "language_switch":
                language_switches.append(rec)
            elif ev_type == "escalation_ticket":
                escalations.append(rec)

        if call_start is None and not turns:
            continue

        call_id = (
            (call_start or {}).get("call_id")
            or (call_end or {}).get("call_id")
            or (turns[0].get("call_id") if turns else path.stem)
        )
        caller = (call_start or {}).get("caller", "")
        started_at = (call_start or {}).get("ts") or (turns[0].get("ts") if turns else "")
        ended_at = (call_end or {}).get("ts", "")
        status = "ended" if call_end is not None else "active"

        first_audio_vals = [
            float(t["first_audio_ms"])
            for t in turns
            if t.get("first_audio_ms") is not None
        ]
        retrieve_vals = [
            float(t["retrieve_ms"])
            for t in turns
            if t.get("retrieve_ms") is not None
        ]
        locked_lang = next(
            (t.get("language_locked") for t in reversed(turns) if t.get("language_locked")),
            None,
        ) or (language_switches[-1].get("language") if language_switches else None)

        wav_candidate = path.with_name(f"{path.stem}_caller.wav")
        wav_path = wav_candidate if wav_candidate.exists() else None

        sessions.append(
            {
                "call_id": call_id,
                "caller": caller,
                "status": status,
                "started_at": started_at,
                "ended_at": ended_at,
                "duration_s": (call_end or {}).get("duration_s"),
                "turn_count": len(turns),
                "turns": turns,
                "low_conf_events": low_conf_events,
                "language_switches": language_switches,
                "escalations": escalations,
                "locked_language": locked_lang,
                "faq_hits": sum(1 for t in turns if t.get("faq_cache_hit")),
                "refusals": sum(1 for t in turns if t.get("refused")),
                "avg_first_audio_ms": (
                    round(sum(first_audio_vals) / len(first_audio_vals), 1)
                    if first_audio_vals
                    else None
                ),
                "avg_retrieve_ms": (
                    round(sum(retrieve_vals) / len(retrieve_vals), 1)
                    if retrieve_vals
                    else None
                ),
                "jsonl_path": path,
                "wav_path": wav_path,
            }
        )

    return sessions


def compute_dashboard_kpis(
    sessions: list[dict[str, Any]],
    tickets: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute top-level KPI metrics across parsed call sessions and helpdesk tickets."""
    total_calls = len(sessions)
    active_calls = sum(1 for s in sessions if s.get("status") == "active")

    all_first_audio: list[float] = []
    all_retrieve: list[float] = []
    lang_counts: Counter[str] = Counter()
    total_turns = 0
    total_faq_hits = 0
    total_refusals = 0

    for sess in sessions:
        turns = sess.get("turns") or []
        total_turns += len(turns)
        total_faq_hits += int(sess.get("faq_hits") or 0)
        total_refusals += int(sess.get("refusals") or 0)
        for t in turns:
            if t.get("first_audio_ms") is not None:
                all_first_audio.append(float(t["first_audio_ms"]))
            if t.get("retrieve_ms") is not None:
                all_retrieve.append(float(t["retrieve_ms"]))
            lang = t.get("language") or sess.get("locked_language")
            if lang:
                lang_counts[str(lang)] += 1

    open_tickets = sum(1 for tk in tickets if str(tk.get("status", "")).lower() == "open")

    return {
        "total_calls": total_calls,
        "active_calls": active_calls,
        "total_turns": total_turns,
        "avg_first_audio_ms": (
            round(sum(all_first_audio) / len(all_first_audio), 1) if all_first_audio else None
        ),
        "avg_retrieve_ms": (
            round(sum(all_retrieve) / len(all_retrieve), 1) if all_retrieve else None
        ),
        "faq_hit_rate": round(total_faq_hits / total_turns, 4) if total_turns else 0.0,
        "refusal_rate": round(total_refusals / total_turns, 4) if total_turns else 0.0,
        "open_tickets": open_tickets,
        "language_counts": dict(lang_counts),
    }


def render_phone_operator_dashboard(log_dir: Path, db_path: Path) -> None:
    """Render the live phone monitor, callback ticket queue, and post-call summaries."""
    import pandas as pd
    import streamlit as st

    hdr_col, btn_col = st.columns([5, 1])
    with hdr_col:
        st.subheader("📞 Phone Monitor & Helpdesk Tickets")
        st.caption("Live tail of `logs/phone_calls/*.jsonl`, audio recordings, and escalation queue.")
    with btn_col:
        st.write("")
        if st.button("🔄 Refresh", use_container_width=True):
            st.rerun()

    store = HelpdeskStore(db_path)
    sessions = load_call_log_sessions(log_dir, limit=50)
    tickets = store.list_tickets(status="all", limit=200)
    summaries = store.list_call_summaries(limit=100)
    kpis = compute_dashboard_kpis(sessions, tickets)

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Total Calls", kpis["total_calls"])
    m2.metric("Active Calls", kpis["active_calls"])
    m3.metric(
        "Avg First Audio",
        f"{kpis['avg_first_audio_ms']:.0f} ms" if kpis["avg_first_audio_ms"] is not None else "-",
    )
    m4.metric(
        "Avg Retrieval",
        f"{kpis['avg_retrieve_ms']:.0f} ms" if kpis["avg_retrieve_ms"] is not None else "-",
    )
    m5.metric("FAQ Hit Rate", f"{kpis['faq_hit_rate']:.0%}")
    m6.metric("Open Tickets", kpis["open_tickets"])

    tab_calls, tab_tickets, tab_summaries = st.tabs(
        ["📞 Live & Recent Calls", "🎫 Callback & Escalation Tickets", "📝 Post-Call Summaries"]
    )

    with tab_calls:
        if not sessions:
            st.info(f"No phone call logs found yet in `{log_dir}`.")
        else:
            call_rows = [
                {
                    "Call ID": s["call_id"],
                    "Status": "🟢 Active" if s["status"] == "active" else "⚪ Ended",
                    "Caller": s["caller"] or "-",
                    "Started": s["started_at"] or "-",
                    "Duration (s)": s["duration_s"] if s["duration_s"] is not None else "-",
                    "Turns": s["turn_count"],
                    "Locked Lang": s["locked_language"] or "auto",
                    "FAQ Hits": s["faq_hits"],
                    "Refusals": s["refusals"],
                    "Avg 1st Audio (ms)": (
                        s["avg_first_audio_ms"] if s["avg_first_audio_ms"] is not None else "-"
                    ),
                }
                for s in sessions
            ]
            st.dataframe(pd.DataFrame(call_rows), hide_index=True, width="stretch")

            labels = [
                f"{s['call_id']} · {s['caller'] or 'Unknown'} · {s['started_at'] or '-'} ({s['status']})"
                for s in sessions
            ]
            chosen_idx = st.selectbox(
                "Inspect Call",
                options=list(range(len(sessions))),
                format_func=lambda idx: labels[idx],
            )
            sel = sessions[chosen_idx]

            c_info, c_audio = st.columns([2, 1])
            with c_info:
                st.markdown(
                    f"**Call `{sel['call_id']}`** · Caller: `{sel['caller'] or '-'}` · "
                    f"Language Lock: `{sel['locked_language'] or 'auto'}` · "
                    f"Low-Conf Drops: `{len(sel['low_conf_events'])}` · "
                    f"Language Switches: `{len(sel['language_switches'])}` · "
                    f"Escalations: `{len(sel['escalations'])}`"
                )
            with c_audio:
                wav_path = sel.get("wav_path")
                if wav_path and Path(wav_path).exists():
                    st.audio(Path(wav_path).read_bytes(), format="audio/wav")

            turns = sel.get("turns") or []
            if turns:
                turn_rows = [
                    {
                        "Turn": t.get("turn_id"),
                        "Language": t.get("language"),
                        "Locked": t.get("language_locked") or "-",
                        "STT Conf": t.get("stt_confidence"),
                        "FAQ Hit": "✅" if t.get("faq_cache_hit") else "",
                        "Refused": "⚠️" if t.get("refused") else "",
                        "Retrieve (ms)": t.get("retrieve_ms"),
                        "1st Token (ms)": t.get("first_token_ms"),
                        "1st Audio (ms)": t.get("first_audio_ms"),
                        "Total (ms)": t.get("total_ms"),
                        "Caller Query": t.get("query", ""),
                        "Assistant Response": t.get("response", ""),
                    }
                    for t in turns
                ]
                st.dataframe(pd.DataFrame(turn_rows), hide_index=True, width="stretch")

            events_extra = (
                sel.get("low_conf_events", [])
                + sel.get("language_switches", [])
                + sel.get("escalations", [])
            )
            if events_extra:
                with st.expander(f"Control & Diagnostic Events ({len(events_extra)})", expanded=False):
                    st.json(events_extra)

    with tab_tickets:
        filter_choice = st.radio(
            "Filter Tickets",
            options=["All", "Open", "Resolved"],
            horizontal=True,
        )
        filtered = store.list_tickets(status=filter_choice.lower(), limit=200)
        if not filtered:
            st.info("No callback or escalation tickets match this filter.")
        else:
            for tk in filtered:
                tid = tk["ticket_id"]
                badge = "🟡 OPEN" if tk["status"] == "open" else "🟢 RESOLVED"
                with st.container(border=True):
                    top_l, top_r = st.columns([4, 1])
                    with top_l:
                        st.markdown(
                            f"**Ticket #{tid}** · {badge} · Call `{tk['call_id']}` · "
                            f"Caller: `{tk['caller_label'] or 'Unknown'}` · "
                            f"Lang: `{tk['language']}` · Reason: `{tk['reason']}`"
                        )
                        st.caption(f"Created: {tk['created_at']}")
                        if tk.get("unresolved_query"):
                            st.write(f"**Query / Topic:** {tk['unresolved_query']}")
                    with top_r:
                        if tk["status"] == "open":
                            if st.button("Mark Resolved", key=f"resolve_tk_{tid}", use_container_width=True):
                                store.update_ticket_status(tid, "resolved")
                                st.rerun()
                        else:
                            if st.button("Reopen", key=f"reopen_tk_{tid}", use_container_width=True):
                                store.update_ticket_status(tid, "open")
                                st.rerun()

    with tab_summaries:
        if not summaries:
            st.info("No completed post-call summaries recorded yet.")
        else:
            df_sum = pd.DataFrame(
                [
                    {
                        "Call ID": row["call_id"],
                        "Caller": row["caller_label"] or "-",
                        "Started": row["started_at"],
                        "Duration (s)": row["duration_s"],
                        "Turns": row["turns"],
                        "Primary Lang": row["primary_language"],
                        "FAQ Hits": row["faq_hits"],
                        "Escalated": "✅" if row["escalated"] else "",
                        "Avg 1st Audio (ms)": row["avg_first_audio_ms"],
                        "Summary": row["summary_text"],
                    }
                    for row in summaries
                ]
            )
            st.dataframe(df_sum, hide_index=True, width="stretch")
            st.download_button(
                "⬇️ Download Call Summaries (CSV)",
                data=df_sum.to_csv(index=False).encode("utf-8"),
                file_name="iiitnr_call_summaries.csv",
                mime="text/csv",
            )
