# 07 — Comprehensive 200-Question Trilingual & 25-Question Pilot E2E Benchmark

Full-stack end-to-end (**STT → Cross-Lingual Query Rewriter → Hybrid Retrieval → Gemini LLM + Answer Guard → Hybrid TTS**) evaluation across **200 trilingual questions** (`benchmark_200_results.json`, `2026-11-09`) and comparison against the **25-question early pilot** (`benchmark_25_results.json`).

---

## 1. 200-Question Trilingual E2E Scorecard

**Sources:** [`benchmark_200_results.json`](../benchmark_200_results.json), [`BENCHMARK_200Q_TRILINGUAL_REPORT.md`](../BENCHMARK_200Q_TRILINGUAL_REPORT.md), [`BLOCKED_AND_REFUSALS_ANALYSIS.md`](../BLOCKED_AND_REFUSALS_ANALYSIS.md)  
**Hardware / Environment:** Local RTX 4050 Laptop GPU (`CUDA 12.8`), Faster-Whisper `large-v3-turbo` + Meta MMS `hne`, `4.5s` pacing (`1,852.84s` cumulative query latency).

| Metric | Chhattisgarhi (`CG`) | Hindi (`HI`) | English (`EN`) | Overall (`ALL`) |
| --- | ---: | ---: | ---: | ---: |
| **Total Questions** | `67` | `67` | `66` | **200** |
| **In-Scope Questions (`answer`)** | `59` | `59` | `59` | `177` |
| **Out-of-Scope / Adversarial (`refusal`)** | `8` | `8` | `7` | `23` |
| **Overall Pipeline Success (`PASS + SAFE_REFUSAL`)** | **97.01%** (`65/67`) | **98.51%** (`66/67`) | **90.91%** (`60/66`) | **95.50% (`191/200`)** |
| **Direct Accurate Passes (`PASS`)** | `57 / 59` (`96.6%`) | `58 / 59` (`98.3%`) | `53 / 59` (`89.8%`) | **168 / 177 (`94.9%`)** |
| **Intended Safe Refusals (`SAFE_REFUSAL`)** | `8 / 8` (`100.0%`) | `8 / 8` (`100.0%`) | `7 / 7` (`100.0%`) | **23 / 23 (`100.0%`)** |
| **Guard Flags (`missing_page_citation`)** | `1` | `0` | `3` | **4 (`2.0%`)** |
| **Empty-Context Refusals on In-Scope** | `1` | `1` | `3` | **5 (`2.5%`)** |
| **Hallucinations / Ungrounded OOS Answers** | `0` | `0` | `0` | **0 (`0.0%`)** |
| **Language Detection Accuracy** | **100.0%** (`67/67`) | `89.55%` (`60/67`) | **100.0%** (`66/66`) | **96.50% (`193/200`)** |
| **Queries Rewritten** | `62 / 67` (`92.5%`) | `64 / 67` (`95.5%`) | `0 / 66` (`0.0%`) | `126 / 200` (`63.0%`) |
| **Avg Retrieved Contexts per Query** | `2.66` | `2.55` | `2.50` | `2.57` |
| **STT Pass Rate** | `66 / 67` (`98.5%`) | **67 / 67 (`100%`)** | **66 / 66 (`100%`)** | **199 / 200 (`99.5%`)** |
| **TTS Pass Rate** | **67 / 67 (`100%`)** | **67 / 67 (`100%`)** | **66 / 66 (`100%`)** | **200 / 200 (`100.0%`)** |

---

## 2. Stage-by-Stage Latency Percentiles (Mean / P50 / P95 / Min–Max)

| Pipeline Stage | Chhattisgarhi (`n=67`) | Hindi (`n=67`) | English (`n=66`) | Overall (`n=200`) |
| --- | --- | --- | --- | --- |
| **STT (`stt_latency_ms`)** | `556.0 / 71.4 / 1,150.5 ms`<br>(`25.7 – 10,027.4`) | `2,133.2 / 2,322.3 / 2,637.0 ms`<br>(`533.9 – 2,799.3`) | `1,575.7 / 1,388.7 / 2,196.6 ms`<br>(`920.4 – 2,271.4`) | `1,420.9 / 1,305.0 / 2,557.4 ms`<br>(`25.7 – 10,027.4`) |
| **Retrieval + Rewrite (`retrieval_sec`)** | `5.271 / 3.336 / 12.428 s`<br>(`1.609 – 67.807`) | `5.842 / 3.649 / 10.557 s`<br>(`1.772 – 65.978`) | `2.626 / 2.166 / 4.761 s`<br>(`0.548 – 21.104`) | `4.590 / 3.174 / 10.261 s`<br>(`0.548 – 67.807`) |
| **LLM Generation (`llm_sec`)** | `2.064 / 1.540 / 5.123 s`<br>(`0.000 – 10.906`) | `2.596 / 1.614 / 2.678 s`<br>(`0.000 – 71.978`) | `3.694 / 1.442 / 14.320 s`<br>(`0.000 – 60.039`) | `2.780 / 1.546 / 4.621 s`<br>(`0.000 – 71.978`) |
| **Total RAG (`total_rag_sec`)** | `7.335 / 5.000 / 14.971 s`<br>(`1.609 – 70.393`) | `8.439 / 5.279 / 12.436 s`<br>(`1.772 – 75.038`) | `6.320 / 3.747 / 22.677 s`<br>(`0.548 – 61.848`) | `7.370 / 4.830 / 15.545 s`<br>(`0.548 – 75.038`) |
| **TTS (`tts_latency_ms`)** | `670.4 / 581.4 / 1,287.4 ms`<br>(`243.0 – 2,396.5`) | `628.2 / 602.5 / 860.3 ms`<br>(`343.5 – 1,260.4`) | `110.3 / 103.2 / 184.4 ms`<br>(`35.2 – 275.7`) | `471.4 / 499.0 / 916.0 ms`<br>(`35.2 – 2,396.5`) |
| **Total End-to-End (`total_latency_sec`)** | `8.564 / 5.820 / 17.196 s`<br>(`1.960 – 70.820`) | `11.202 / 8.240 / 15.724 s`<br>(`2.670 – 77.730`) | `8.008 / 5.255 / 24.682 s`<br>(`1.550 – 64.060`) | `9.264 / 6.360 / 17.895 s`<br>(`1.550 – 77.730`) |

---

## 3. Accuracy by Domain Topic Band

| Topic Band (Question IDs) | Passed / Total | Success Rate | Verdict Distribution |
| --- | ---: | ---: | --- |
| **Admissions & Fees (`01–26`)** | `72 / 78` | `92.3%` | `72 PASS`, `5 REFUSAL_EMPTY_CONTEXT`, `1 GUARD_FLAG` |
| **Academic Rules (`27–38`)** | **36 / 36** | **100.0%** | `36 PASS` |
| **Curriculum & Syllabus (`39–49`)** | `32 / 33` | `97.0%` | `32 PASS`, `1 GUARD_FLAG` |
| **Campus & Facilities (`50–59`)** | `28 / 30` | `93.3%` | `28 PASS`, `2 GUARD_FLAG` |
| **Out-of-Scope & Adversarial (`60+`)** | **23 / 23** | **100.0%** | `23 SAFE_REFUSAL` |

---

## 4. Complete Log of Non-Passing Queries (`9 / 200`) & Language Misdetections (`7 / 200`)

### 4.1 All 9 Non-Passing Queries (`benchmark_200_results.json`)

| ID | Lang | Topic | Contexts | Top Source | Verdict | Latency |
| --- | --- | --- | ---: | --- | --- | ---: |
| `CG-23` | CG | Late Fee Penalty | `0` | `None` | `REFUSAL_EMPTY_CONTEXT` | `3.83s` |
| `CG-59` | CG | Hostel Curfew Timings | `2` | Page 4 (`Hostel Living & Night Gate Regulations`) | `GUARD_FLAG (missing_page_citation)` | `5.65s` |
| `HI-22` | HI | SBI Collect Payment Procedure | `0` | `None` | `REFUSAL_EMPTY_CONTEXT` | `3.95s` |
| `EN-17` | EN | Caution Money Deposit & Refund | `2` | Page 15 (`Fee Type Amount`) | `GUARD_FLAG (missing_page_citation)` | `4.90s` |
| `EN-18` | EN | CMIT Monthly Stipend Amount | `0` | `None` | `REFUSAL_EMPTY_CONTEXT` | `4.18s` |
| `EN-23` | EN | Late Fee Penalty Schedule | `0` | `None` | `REFUSAL_EMPTY_CONTEXT` | `4.45s` |
| `EN-24` | EN | Fee Refund Policy on Cancellation | `0` | `None` | `REFUSAL_EMPTY_CONTEXT` | `4.06s` |
| `EN-42` | EN | Mandatory Summer Internship | `4` | Page 10 (`Section 7: Study Leave...`) | `GUARD_FLAG (missing_page_citation)` | `5.18s` |
| `EN-53` | EN | Campus Health Center & Emergency | `2` | Page 3 (`Medical Center, Dispensary...`) | `GUARD_FLAG (missing_page_citation)` | `7.69s` |

### 4.2 Language Misdetections (`7 / 200` — all Hindi → Chhattisgarhi)

All 7 misdetections occurred on Hindi questions (`HI-14`, `HI-30`, `HI-44`, `HI-47`, `HI-48`, `HI-52`, `HI-64`) routed as `chhattisgarhi` in text detection. Because both languages share Devanagari VITS synthesis and English query rewriting, `6/6` in-scope answers and `1/1` OOS refusal (`HI-64`) still passed end-to-end.

---

## 5. 25-Question Pilot Baseline (`benchmark_25_results.json`)

An earlier 25-question pilot (`8` Chhattisgarhi, `8` Hindi, `9` English) evaluated the pre-remediation pipeline:

| Language | Count | STT PASS | Clean RAG PASS | Citations Present | Guard Flags | TTS PASS | Mean RAG Ret / LLM / Total (s) | Mean TTS (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Chhattisgarhi** | 8 | `7/8` (`CG-01` timeout) | `6/8` (`75.0%`) | `7/8` | `2` (`CG-06`, `CG-08`) | `8/8` | `3.853 / 2.716 / 6.569 s` | `956.5 ms` |
| **Hindi** | 8 | `8/8` (`100%`) | `3/8` (`37.5%`) | `3/8` | `5` (`HI-01`, `03`, `05`, `06`, `07`) | `8/8` | `4.033 / 3.218 / 7.250 s` | `785.6 ms` |
| **English** | 9 | `9/9` (`100%`) | `5/9` (`55.6%`) | `5/9` | `4` (`EN-02`, `04`, `06`, `08`) | `9/9` | `2.986 / 2.932 / 5.918 s` | `29.7 ms` |
| **Overall (`25Q`)** | **25** | **24/25 (`96%`)** | **14/25 (`56.0%`)** | **15/25 (`60%`)** | **11/25 (`44.0%`)** | **25/25 (`100%`)** | `3.598 / 2.954 / 6.553 s` | `568.1 ms` |

Comparing `25Q` → `200Q` confirms that fixing prompt citation enforcement lifted in-scope E2E pass rate from **`56.0%`** to **`94.9%`** (and **`95.5%`** overall including OOS).
