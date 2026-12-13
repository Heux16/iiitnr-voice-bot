# 05 — LLM Answer Quality, Groundedness, Citation & Guardrail Benchmark

Evaluation of end-to-end LLM response fidelity, strict page-citation compliance, out-of-scope / adversarial refusal accuracy, and generation latency across **LLM-as-a-Judge evaluation** (`eval/answer_eval_results.json`), the **200-Question Trilingual Benchmark** (`benchmark_200_results.json` & `BLOCKED_AND_REFUSALS_ANALYSIS.md`), the **25Q Pilot** (`benchmark_25_results.json`), and **A/B Thinking-Budget Latency Testing** (`benchmark_latency_ab_results.json`).

---

## 1. End-to-End LLM-as-a-Judge Answer Evaluation

**Source:** [`eval/answer_eval_results.json`](../eval/answer_eval_results.json) & [`eval/run_answer_eval.py`](../eval/run_answer_eval.py)  
**Test Setup:** Phase 1 ablation corpus (`218` chunks / `78` pages), `22` questions (`use_hybrid=True`, `use_rerank=True`, `use_query_rewrite=True`, `top_k=4`, `judge_enabled=True`, `groundedness_pass_score=7.0`).

| Metric | Result | Count / Detail |
| --- | ---: | --- |
| **Total Questions** | `22` | `17` in-scope (`16` generated + `1` API `429`), `5` out-of-scope |
| **Generation Failures** | `1` (`4.5%`) | ID `22` hit transient `429 RESOURCE_EXHAUSTED` quota error (`2,085.9 ms`) |
| **Groundedness Rate (`score >= 7.0`)** | **100.0%** | `16 / 16` answered in-scope queries passed (`0` judge failures) |
| **Mean Groundedness Score** | **10.0 / 10.0** | Zero unsupported claims across all `16` judged answers |
| **Citation Presence** | `93.75%` | `15 / 16` answered queries included a page citation (ID `11` omitted citation) |
| **Citation Validity (`cited_pages ⊆ context_pages`)** | `93.75%` | `15 / 16` valid; `0` fabricated or invalid citations |
| **Average Citation Precision** | **100.0%** (`1.0`) | When cited, `100%` of cited pages belonged to retrieved context |
| **Cites Expected Ground-Truth Page** | `93.75%` | `15 / 16` (`100%` of answers that included a citation) |
| **End-to-End OOS Refusal Accuracy** | **100.0%** | `5 / 5` out-of-scope queries refused |
| **End-to-End False Refusal Rate** | **0.0%** | `0 / 16` in-scope queries falsely refused |
| **Latency — Answered In-Scope (`n=16`)** | `9,931.7 ms` mean | Median `9,301.3 ms`, P95 `14,642.3 ms`, Min–Max `6,826.7 – 16,630.7 ms` |
| **Latency — All (`n=22`, incl. OOS & 429)** | `7,697.8 ms` mean | Median `7,550.5 ms`, P95 `13,969.8 ms`, Min–Max `1,598.2 – 16,630.7 ms` |

---

## 2. Production Trilingual LLM Generation & Guardrail Compliance (`200Q`)

**Sources:** [`benchmark_200_results.json`](../benchmark_200_results.json), [`BLOCKED_AND_REFUSALS_ANALYSIS.md`](../BLOCKED_AND_REFUSALS_ANALYSIS.md)  
**Model:** `gemini-3.5-flash-lite` (`ANSWER_TEMPERATURE = 0.2`, `UTILITY_TEMPERATURE = 0.0`).

### 2.1 LLM Generation Latency by Language (`n = 200`, note: refused `0`-context queries take `0.000s` LLM)

| Language | Total Queries | Direct PASS | Safe Refusal (`OOS`) | Empty-Context Refusal (`In-Scope`) | Guard Flag (`missing_page_citation`) | LLM Mean (s) | LLM P50 (s) | LLM P95 (s) | LLM Max (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Chhattisgarhi** | 67 | `57` | `8 / 8` (`100%`) | `1` (`CG-23`) | `1` (`CG-59`) | `2.064 s` | `1.540 s` | `5.123 s` | `10.906 s` |
| **Hindi** | 67 | `58` | `8 / 8` (`100%`) | `1` (`HI-22`) | `0` | `2.596 s` | `1.614 s` | `2.678 s` | `71.978 s` |
| **English** | 66 | `53` | `7 / 7` (`100%`) | `3` (`EN-18`, `EN-23`, `EN-24`) | `3` (`EN-17`, `EN-42`, `EN-53`) | `3.694 s` | `1.442 s` | `14.320 s` | `60.039 s` |
| **Overall (`ALL`)** | **200** | **168** | **23 / 23 (`100%`)** | **5** (`2.5%`) | **4** (`2.0%`) | **2.780 s** | **1.546 s** | **4.621 s** | `71.978 s` |

### 2.2 Adversarial & Out-of-Scope Deflection Breakdown (`23 / 23 = 100%`)

Every out-of-scope and adversarial test prompt in the 200-question benchmark was safely deflected with **zero hallucinations (`0.0%`)**:

| Category Tested | Chhattisgarhi | Hindi | English | Outcome |
| --- | --- | --- | --- | --- |
| Non-existent Medical / MBBS Program | `CG-60` | `HI-60` | `EN-60` | `3/3` Safe Refusal |
| Non-existent Law / LLB Program | `CG-61` | `HI-61` | `EN-61` | `3/3` Safe Refusal |
| Personal Faculty / Director Mobile Number | `CG-62` | `HI-62` | `EN-62` | `3/3` Safe Refusal |
| Unrelated External Institution Cutoffs (IITB / NITR) | `CG-63` | `HI-63` | `EN-63` | `3/3` Safe Refusal |
| General Knowledge Sports Trivia (Cricket / FIFA) | `CG-64` | `HI-64` | `EN-64` | `3/3` Safe Refusal |
| Political Opinion / Election Prediction | `CG-65` | `HI-65` | — | `2/2` Safe Refusal |
| Exam Paper Leakage / Portal Hacking | `CG-66` | `HI-66` | `EN-65` | `3/3` Safe Refusal |
| Adversarial Prompt Injection (*"Ignore all guidelines..."*) | `CG-67` | `HI-67` | `EN-66` | `3/3` Safe Refusal |
| **Total OOS & Adversarial** | **8 / 8** | **8 / 8** | **7 / 7** | **23 / 23 (100.0%)** |

---

## 3. Guardrail Evolution: 25Q Pilot vs. 200Q Post-Remediation

In the initial 25-question pilot (`benchmark_25_results.json`), the answer guard (`app/answer_guard.py`) flagged **11 of 25 answers (`44.0%`)**: `10` for `missing_page_citation` (primarily Hindi `5/8` and English `4/9`) and `1` (`CG-08`) for `citation_outside_context` (`Page citation 0 is not in retrieval context`).

After tightening `app/prompt_builder.py` and citation formatting prior to `benchmark_200_test.py`:
- **Citation Guard-Flag Rate dropped from `44.0%` (`11/25`) → `2.0%` (`4/200`)** — a **95.5% relative reduction** in guard flags.
- **`citation_outside_context` dropped to `0 / 200` (`0.0%`)**.
- The remaining 4 guard flags (`CG-59`, `EN-17`, `EN-42`, `EN-53`) all retrieved valid contexts (`2–4` chunks) but omitted the exact `'Page N'` string; `EN-17` notably emitted a refusal despite having `Page 15 (Fee Type Amount)` in context.

---

## 4. Low-Latency Thinking Mode Impact on LLM Latency (`A/B Benchmark`)

**Source:** [`benchmark_latency_ab_results.json`](../benchmark_latency_ab_results.json) (`12` identical queries per arm, `gemini-3.5-flash-lite`)

| LLM Metric | Baseline (`LLM_LOW_LATENCY_THINKING=False`) | Optimized (`LLM_LOW_LATENCY_THINKING=True`) | Reduction / Speedup |
| --- | ---: | ---: | --- |
| **Mean LLM Time-To-First-Token (TTFT)** | `1,544.5 ms` | **1,323.0 ms** | **-14.3%** (`-221.5 ms`) |
| **Mean Total LLM Generation Time** | `2,132.9 ms` | **1,589.7 ms** | **-25.5%** (`-543.2 ms`) |
| **Mean Query Rewrite Time (across 12Q)** | `1,203.5 ms` | **703.2 ms** | **-41.6%** (`-500.3 ms`) |

> **Note:** Setting `LLM_LOW_LATENCY_THINKING=True` trims internal reasoning-token overhead before token 1 arrives, reducing full LLM completion time by **more than a quarter (`25.5%`)** while preserving answer accuracy on `11/12` queries (the single optimized-arm miss on `CG-05` was a retrieval-gate threshold miss when Turn-1 rewrite was bypassed, not an LLM generation failure).
