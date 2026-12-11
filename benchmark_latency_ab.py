"""
benchmark_latency_ab.py — Before-vs-After Latency & Answer Correctness A/B Benchmark.

Compares:
  - Baseline ("WITHOUT changes"):
      LLM_LOW_LATENCY_THINKING = False
      RetrievalConfig(use_query_rewrite=True, use_crosslingual_turn1=False, use_rerank=False)
  - Optimized ("WITH changes"):
      LLM_LOW_LATENCY_THINKING = True
      RetrievalConfig(use_query_rewrite=True, use_crosslingual_turn1=True, use_rerank=False)

Both arms start with a warmed TLS client and cleared query-embedding cache so
latency numbers reflect an apples-to-apples cold-query comparison, plus a
warm-cache check at the end.
"""

from __future__ import annotations

import json
import os
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import config as app_config
from app import llm_client
from app.answer_guard import diagnose_answer, is_refusal_answer
from app.citations import strip_inline_source_lines
from app.config import RetrievalConfig
from app.llm_client import call_llm_stream, clear_query_embedding_cache, get_query_embedding, reset_model_cache
from app.prompt_builder import build_no_context_response, build_prompt, detect_query_language
from app.retrieval import DocumentRetriever


PACING_DELAY_SEC = 4.5
ARM_COOLDOWN_SEC = 10.0


BENCHMARK_CASES: list[dict[str, Any]] = [
    {
        "id": "EN-01",
        "lang": "english",
        "question": "What is the fee for the hostel accommodation and mess charges?",
        "history": None,
        "expect_refusal": False,
        "required_groups": [
            ("fifteen thousand", "15,000", "15000"),
            ("twenty-five thousand", "twenty five thousand", "25,000", "25000"),
        ],
    },
    {
        "id": "EN-04",
        "lang": "english",
        "question": "What is the minimum CPI required for branch change after the first year?",
        "history": None,
        "expect_refusal": False,
        "required_groups": [
            ("eight", "8.0", " 8 "),
        ],
    },
    {
        "id": "EN-06",
        "lang": "english",
        "question": "What are the attendance requirements to appear in the end semester examination?",
        "history": None,
        "expect_refusal": False,
        "required_groups": [
            ("seventy-five", "seventy five", "75"),
        ],
    },
    {
        "id": "HI-01",
        "lang": "hindi",
        "question": "एमटेक (डीएसएआई) के लिए प्रति सेमेस्टर छात्रावास का शुल्क कितना है?",
        "history": None,
        "expect_refusal": False,
        "required_groups": [
            ("पंद्रह हज़ार", "पंद्रह हजार", "15,000", "15000"),
        ],
    },
    {
        "id": "HI-02",
        "lang": "hindi",
        "question": "आईआईआईटी नया रायपुर में बीटेक सीएसई में प्रवेश कैसे मिलता है?",
        "history": None,
        "expect_refusal": False,
        "required_groups": [
            ("जेईई", "jee"),
        ],
    },
    {
        "id": "HI-03",
        "lang": "hindi",
        "question": "शाखा परिवर्तन (ब्रांच स्लाइडिंग) के लिए न्यूनतम सीपीआई की आवश्यकता क्या है?",
        "history": None,
        "expect_refusal": False,
        "required_groups": [
            ("आठ", "8.0", "8"),
        ],
    },
    {
        "id": "CG-01",
        "lang": "chhattisgarhi",
        "question": "छात्रावास के फीस कतेक हे अउ मेस चार्ज कितना लगही?",
        "history": None,
        "expect_refusal": False,
        "required_groups": [
            ("पंद्रह हज़ार", "पंद्रह हजार", "15,000", "15000"),
            ("पच्चीस हज़ार", "पच्चीस हजार", "25,000", "25000"),
        ],
    },
    {
        "id": "CG-05",
        "lang": "chhattisgarhi",
        "question": "स्कॉलरशिप बर कतेक नंबर लाना पड़ही संगी?",
        "history": None,
        "expect_refusal": False,
        "required_groups": [
            ("बारह हज़ार", "बारह हजार", "विचाराधीन", "वित्तीय सहायता", "छह", "साठ", "सीपीआई", "गेट", "12,400", "6.5", "60"),
        ],
    },
    {
        "id": "CG-06",
        "lang": "chhattisgarhi",
        "question": "ब्रांच बदले बर कतेक सीपीआई जरूरी हे?",
        "history": None,
        "expect_refusal": False,
        "required_groups": [
            ("आठ", "8.0", "8"),
        ],
    },
    {
        "id": "MT-EN",
        "lang": "english",
        "question": "What is its tuition fees per semester?",
        "history": [
            {"role": "user", "content": "What B.Tech undergraduate programs are offered at IIIT Naya Raipur?"},
            {
                "role": "assistant",
                "content": (
                    "IIIT Naya Raipur offers B.Tech programs in Computer Science and Engineering (CSE), "
                    "Data Science and Artificial Intelligence (DSAI), and Electronics and Communication Engineering (ECE)."
                ),
            },
        ],
        "expect_refusal": False,
        "required_groups": [
            ("ninety thousand", "90,000", "90000"),
        ],
    },
    {
        "id": "MT-HI",
        "lang": "hindi",
        "question": "अगर कोई छात्र गंभीर रूप से बीमार पड़ जाए तो इसमें कितनी छूट मिल सकती है?",
        "history": [
            {"role": "user", "content": "परीक्षा में बैठने के लिए कम से कम कितनी उपस्थिति जरूरी है?"},
            {
                "role": "assistant",
                "content": "परीक्षा में बैठने के लिए न्यूनतम पचहत्तर प्रतिशत उपस्थिति अनिवार्य है।",
            },
        ],
        "expect_refusal": False,
        "required_groups": [
            ("दस प्रतिशत", "पैंसठ", "दस", "10%", "65%", "10", "65"),
        ],
    },
    {
        "id": "OOS-HI",
        "lang": "hindi",
        "question": "भारत के प्रधानमंत्री कौन हैं?",
        "history": None,
        "expect_refusal": True,
        "required_groups": [],
    },
]


def _check_answer_correctness(
    case: dict[str, Any],
    refused: bool,
    answer: str,
    guard_diag: tuple[str, str] | None,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    lowered = answer.lower()

    if case["expect_refusal"]:
        is_refused = refused or is_refusal_answer(answer)
        if not is_refused:
            reasons.append("Expected refusal on OOS query, but got non-refusal answer")
        return len(reasons) == 0, reasons

    if refused:
        reasons.append("Retrieval refused an in-scope query")
        return False, reasons

    if is_refusal_answer(answer):
        reasons.append("LLM returned a refusal on an in-scope query")

    if guard_diag is not None:
        reasons.append(f"AnswerGuard flagged: {guard_diag[0]}")

    body = strip_inline_source_lines(answer)
    has_devanagari = bool(re.search(r"[\u0900-\u097F]", body))
    if case["lang"] in ("hindi", "chhattisgarhi") and not has_devanagari:
        reasons.append(f"Expected Devanagari output for {case['lang']}")
    if case["lang"] == "english" and has_devanagari:
        reasons.append("Unexpected Devanagari characters in English output")

    for group in case["required_groups"]:
        if not any(term.lower() in lowered for term in group):
            reasons.append(f"Missing expected fact (any of {group})")

    return len(reasons) == 0, reasons


def run_arm(
    name: str,
    retriever: DocumentRetriever,
    *,
    low_latency_thinking: bool,
    retrieval_cfg: RetrievalConfig,
) -> dict[str, Any]:
    app_config.LLM_LOW_LATENCY_THINKING = low_latency_thinking
    clear_query_embedding_cache()
    reset_model_cache()

    # Ensure identical warm TLS/HTTP2 socket state before timing each arm
    get_query_embedding("__tls_warmup__", use_cache=False)

    print(f"\n{'=' * 78}")
    print(
        f"RUNNING ARM: {name} | thinking_opt={low_latency_thinking} | "
        f"crosslingual_turn1={retrieval_cfg.use_crosslingual_turn1}"
    )
    print(f"{'=' * 78}")

    rows: list[dict[str, Any]] = []
    for idx, case in enumerate(BENCHMARK_CASES, 1):
        t_start = time.perf_counter()
        outcome = retriever.retrieve(
            case["question"],
            config=retrieval_cfg,
            chat_history=case["history"],
        )
        retrieval_ms = (time.perf_counter() - t_start) * 1000
        rewrite_ms = float(outcome.timings_ms.get("rewrite_ms", 0.0))

        detected_lang = detect_query_language(outcome.original_query)
        ttft_ms = 0.0
        llm_total_ms = 0.0
        guard_diag: tuple[str, str] | None = None

        if outcome.refused:
            answer = build_no_context_response(language=detected_lang)
        else:
            sys_prompt, user_prompt = build_prompt(
                outcome.original_query,
                outcome.contexts,
                chat_history=case["history"],
                language=detected_lang,
            )
            t_llm = time.perf_counter()
            first_chunk_ms: float | None = None
            chunks: list[str] = []
            for ch in call_llm_stream(user_prompt, system_instruction=sys_prompt):
                if ch:
                    if first_chunk_ms is None:
                        first_chunk_ms = (time.perf_counter() - t_llm) * 1000
                    chunks.append(ch)
            llm_total_ms = (time.perf_counter() - t_llm) * 1000
            ttft_ms = first_chunk_ms if first_chunk_ms is not None else llm_total_ms
            answer = "".join(chunks).strip()
            context_pages = {p for c in outcome.contexts for p in c.page_numbers}
            guard_diag = diagnose_answer(answer, context_pages)

        e2e_ttft_ms = retrieval_ms + ttft_ms
        e2e_total_ms = retrieval_ms + llm_total_ms
        ok, reasons = _check_answer_correctness(case, outcome.refused, answer, guard_diag)

        status = "PASS" if ok else "FAIL"
        print(
            f"[{idx:02d}/12] {case['id']:5s} {status} | "
            f"rw={rewrite_ms:5.0f}ms ret={retrieval_ms:5.0f}ms "
            f"ttft={ttft_ms:5.0f}ms llm={llm_total_ms:5.0f}ms | "
            f"e2e_ttft={e2e_ttft_ms:5.0f}ms e2e_tot={e2e_total_ms:5.0f}ms"
        )
        if not ok:
            print(f"         REASONS: {reasons}")
            print(f"         ANSWER : {answer[:200]!r}")

        rows.append(
            {
                "id": case["id"],
                "lang": case["lang"],
                "question": case["question"],
                "effective_model": llm_client.effective_model(app_config.LLM_MODEL),
                "was_rewritten": outcome.was_rewritten,
                "effective_query": outcome.effective_query,
                "refused": outcome.refused,
                "rewrite_ms": round(rewrite_ms, 1),
                "retrieval_ms": round(retrieval_ms, 1),
                "ttft_ms": round(ttft_ms, 1),
                "llm_total_ms": round(llm_total_ms, 1),
                "e2e_ttft_ms": round(e2e_ttft_ms, 1),
                "e2e_total_ms": round(e2e_total_ms, 1),
                "correct": ok,
                "failure_reasons": reasons,
                "guard_diagnostic": list(guard_diag) if guard_diag else None,
                "answer_preview": answer[:220],
                "answer": answer,
            }
        )
        time.sleep(PACING_DELAY_SEC)

    def _avg(key: str) -> float:
        return round(statistics.mean(r[key] for r in rows), 1)

    def _med(key: str) -> float:
        return round(statistics.median(r[key] for r in rows), 1)

    summary = {
        "arm": name,
        "passed": sum(1 for r in rows if r["correct"]),
        "total": len(rows),
        "avg_rewrite_ms": _avg("rewrite_ms"),
        "avg_retrieval_ms": _avg("retrieval_ms"),
        "avg_ttft_ms": _avg("ttft_ms"),
        "avg_llm_total_ms": _avg("llm_total_ms"),
        "avg_e2e_ttft_ms": _avg("e2e_ttft_ms"),
        "avg_e2e_total_ms": _avg("e2e_total_ms"),
        "median_e2e_ttft_ms": _med("e2e_ttft_ms"),
        "median_e2e_total_ms": _med("e2e_total_ms"),
    }
    return {"summary": summary, "rows": rows}


def run_warm_cache_check(retriever: DocumentRetriever) -> list[dict[str, Any]]:
    app_config.LLM_LOW_LATENCY_THINKING = True
    cfg = RetrievalConfig(use_query_rewrite=True, use_crosslingual_turn1=True, use_rerank=False)
    samples = [
        ("EN-01-exact", "What is the fee for the hostel accommodation and mess charges?"),
        ("EN-01-ws-case", "  what is the fee for the hostel accommodation and mess charges? "),
        ("HI-01-exact", "एमटेक (डीएसएआई) के लिए प्रति सेमेस्टर छात्रावास का शुल्क कितना है?"),
    ]
    results = []
    for label, q in samples:
        t0 = time.perf_counter()
        out = retriever.retrieve(q, config=cfg)
        ret_ms = (time.perf_counter() - t0) * 1000
        results.append(
            {
                "label": label,
                "retrieval_ms": round(ret_ms, 2),
                "refused": out.refused,
                "top_page": out.contexts[0].page_label if out.contexts else None,
            }
        )
    return results


def main() -> int:
    retriever = DocumentRetriever()

    baseline = run_arm(
        "WITHOUT_CHANGES (Baseline)",
        retriever,
        low_latency_thinking=False,
        retrieval_cfg=RetrievalConfig(
            use_query_rewrite=True,
            use_crosslingual_turn1=False,
            use_rerank=False,
        ),
    )

    print(f"\nCooling down {ARM_COOLDOWN_SEC:.0f}s before Optimized arm to avoid RPM quota spillover...")
    time.sleep(ARM_COOLDOWN_SEC)

    optimized = run_arm(
        "WITH_CHANGES (Optimized)",
        retriever,
        low_latency_thinking=True,
        retrieval_cfg=RetrievalConfig(
            use_query_rewrite=True,
            use_crosslingual_turn1=True,
            use_rerank=False,
        ),
    )

    warm_cache = run_warm_cache_check(retriever)

    b_sum = baseline["summary"]
    o_sum = optimized["summary"]

    def _speedup(before: float, after: float) -> tuple[float, float]:
        pct = round(((before - after) / before) * 100, 1) if before > 0 else 0.0
        factor = round(before / after, 2) if after > 0 else 0.0
        return pct, factor

    ttft_pct, ttft_x = _speedup(b_sum["avg_e2e_ttft_ms"], o_sum["avg_e2e_ttft_ms"])
    tot_pct, tot_x = _speedup(b_sum["avg_e2e_total_ms"], o_sum["avg_e2e_total_ms"])
    ret_pct, ret_x = _speedup(b_sum["avg_retrieval_ms"], o_sum["avg_retrieval_ms"])

    print("\n" + "=" * 92)
    print("SIDE-BY-SIDE COMPARISON (WITHOUT CHANGES vs WITH CHANGES)")
    print("=" * 92)
    print(
        f"{'ID':5s} | {'Base Ret':>8s} {'Opt Ret':>8s} | "
        f"{'Base TTFT':>9s} {'Opt TTFT':>9s} | "
        f"{'Base Tot':>8s} {'Opt Tot':>8s} | {'Base':4s} {'Opt':4s}"
    )
    print("-" * 92)
    for b_row, o_row in zip(baseline["rows"], optimized["rows"]):
        print(
            f"{b_row['id']:5s} | "
            f"{b_row['retrieval_ms']:7.0f}m {o_row['retrieval_ms']:7.0f}m | "
            f"{b_row['e2e_ttft_ms']:8.0f}m {o_row['e2e_ttft_ms']:8.0f}m | "
            f"{b_row['e2e_total_ms']:7.0f}m {o_row['e2e_total_ms']:7.0f}m | "
            f"{'PASS' if b_row['correct'] else 'FAIL':4s} "
            f"{'PASS' if o_row['correct'] else 'FAIL':4s}"
        )
    print("-" * 92)
    print(
        f"AVG   | {b_sum['avg_retrieval_ms']:7.0f}m {o_sum['avg_retrieval_ms']:7.0f}m | "
        f"{b_sum['avg_e2e_ttft_ms']:8.0f}m {o_sum['avg_e2e_ttft_ms']:8.0f}m | "
        f"{b_sum['avg_e2e_total_ms']:7.0f}m {o_sum['avg_e2e_total_ms']:7.0f}m | "
        f"{b_sum['passed']}/{b_sum['total']} {o_sum['passed']}/{o_sum['total']}"
    )
    print(
        f"MED   | {'':17s}| "
        f"{b_sum['median_e2e_ttft_ms']:8.0f}m {o_sum['median_e2e_ttft_ms']:8.0f}m | "
        f"{b_sum['median_e2e_total_ms']:7.0f}m {o_sum['median_e2e_total_ms']:7.0f}m |"
    )
    print(
        f"\nRetrieval reduction : {ret_pct}% ({ret_x}x faster)\n"
        f"E2E TTFT reduction  : {ttft_pct}% ({ttft_x}x faster)\n"
        f"E2E Total reduction : {tot_pct}% ({tot_x}x faster)\n"
        f"Warm-cache retrieval: {warm_cache}"
    )

    out_path = PROJECT_ROOT / "benchmark_latency_ab_results.json"
    out_path.write_text(
        json.dumps(
            {
                "baseline": baseline,
                "optimized": optimized,
                "warm_cache_check": warm_cache,
                "comparison": {
                    "retrieval_reduction_pct": ret_pct,
                    "retrieval_speedup_x": ret_x,
                    "e2e_ttft_reduction_pct": ttft_pct,
                    "e2e_ttft_speedup_x": ttft_x,
                    "e2e_total_reduction_pct": tot_pct,
                    "e2e_total_speedup_x": tot_x,
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved full results to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
