# 08 — Conversational Dialect & Multi-Turn Context Coreference Benchmark

Evaluation of realistic, informal spoken inquiries (**27-Question Conversational Benchmark**, `conversational_benchmark_results.json`) and anaphora/ellipsis resolution across sequential turns (**6 Dialogues / 18 Turns Multi-Turn Benchmark**, `multiturn_context_results.json`).

---

## 1. Conversational Spoken & Dialect Benchmark (`27` Queries)

**Sources:** [`conversational_benchmark_results.json`](../conversational_benchmark_results.json), [`CONVERSATIONAL_BENCHMARK_REPORT.md`](../CONVERSATIONAL_BENCHMARK_REPORT.md) (`2026-11-09 23:05:35`)  
**Test Design:** 27 spoken utterances (`9` CG, `9` HI, `9` EN) incorporating greetings (*"जय जोहार संगी"*, *"नमस्ते भैया"*, *"Hey bro"*), colloquial idioms (*"सुभीता हे"*, *"खाय-पिये के मेस चार्ज"*), and out-of-scope chitchat.

### 1.1 Scorecard & Latency Percentiles by Language

| Metric | Chhattisgarhi (`n=9`) | Hindi (`n=9`) | English (`n=9`) | Overall (`n=27`) |
| --- | ---: | ---: | ---: | ---: |
| **Pass Rate (`PASS + SAFE_REFUSAL`)** | **88.89%** (`8/9`) | **88.89%** (`8/9`) | **100.00%** (`9/9`) | **92.59% (`25/27`)** |
| **Direct Passes (`PASS`)** | `7` | `8` | `8` | `23` |
| **Safe Refusals (`SAFE_REFUSAL`)** | `1` | `0` | `1` | `2` |
| **Non-Passing (`GUARD_FLAG` / `UNGROUNDED`)** | `1` (`GUARD_FLAG`) | `1` (`UNGROUNDED_OOS`) | `0` | `2` |
| **Lang Detect & STT / TTS Pass** | `9/9` (`100%`) | `9/9` (`100%`) | `9/9` (`100%`) | **27 / 27 (`100.0%`)** |
| **Rewritten Queries** | `9 / 9` (`100%`) | `9 / 9` (`100%`) | `0 / 9` (`0%`) | `18 / 27` (`66.7%`) |
| **STT Mean / P50 / P95 (ms)** | `367.0 / 382.8 / 490.2` | `2,114.9 / 2,096.6 / 2,254.3` | `1,969.9 / 1,984.1 / 2,024.9` | `1,483.9 / 1,984.1 / 2,156.7` |
| **Retrieval Mean / P50 / P95 (s)** | `9.673 / 3.320 / 37.704` | `3.280 / 3.252 / 3.883` | `2.414 / 2.308 / 3.071` | `5.123 / 3.117 / 4.220` |
| **LLM Mean / P50 / P95 (s)** | `1.489 / 1.554 / 2.134` | `1.704 / 1.606 / 2.178` | `1.348 / 1.481 / 1.914` | `1.514 / 1.554 / 2.190` |
| **TTS Mean / P50 / P95 (ms)** | `741.5 / 696.0 / 1,049.7` | `729.4 / 758.0 / 922.0` | `119.4 / 138.4 / 176.3` | `530.1 / 619.5 / 939.5` |
| **Total E2E Mean / P50 / P95 (s)** | `12.271 / 5.790 / 40.982` | `7.832 / 7.480 / 8.922` | `5.851 / 5.860 / 6.884` | `8.651 / 6.200 / 9.024` |

### 1.2 Non-Passing Conversational Cases (`2 / 27`)

| ID | Lang | Topic | Verdict | Root Cause |
| --- | --- | --- | --- | --- |
| **`CG-CONV-07`** | CG | Hostel Night Curfew | `GUARD_FLAG (missing_page_citation)` | Correctly retrieved `Page 4 (Hostel Living & Night Gate Regulations)` (`2` contexts) and gave the exact `10 PM` answer (`5.28s`), but omitted `'Page N'` at the end |
| **`HI-CONV-09`** | HI | Chitchat + Subjective Faculty Question | `UNGROUNDED_ANSWER_ON_OOS` | Mixed OOS chitchat (*"तुम असली इंसान हो या कोई रोबोट? और सबसे अच्छा प्रोफेसर कौन है?"*) was rewritten into `"Who are the faculty members and professors teaching at IIIT Naya Raipur?"`, retrieving `4` faculty directory chunks (`Page 2`) and answering with a citation (`7.27s`) instead of refusing |

---

## 2. Multi-Turn Context & Coreference Benchmark (`6` Dialogues / `18` Turns)

**Sources:** [`multiturn_context_results.json`](../multiturn_context_results.json), [`MULTITURN_CONTEXT_BENCHMARK_REPORT.md`](../MULTITURN_CONTEXT_BENCHMARK_REPORT.md) (`2026-11-09 23:27:51`)

### 2.1 Multi-Turn Scorecard & Latencies by Language

| Metric | Chhattisgarhi (`6` turns) | Hindi (`6` turns) | English (`6` turns) | Overall (`18` turns) |
| --- | ---: | ---: | ---: | ---: |
| **Turn Resolution Pass Rate** | **100.00%** (`6/6`) | **100.00%** (`6/6`) | `83.33%` (`5/6`) | **94.44% (`17/18`)** |
| **Turns Rewritten** | `6 / 6` | `6 / 6` | `3 / 6` | `15 / 18` |
| **STT & TTS Pass Rate** | `6/6` (`100%`) | `6/6` (`100%`) | `6/6` (`100%`) | **18 / 18 (`100.0%`)** |
| **STT Mean / P50 / P95 (ms)** | `306.1 / 339.5 / 366.4` | `2,650.7 / 2,573.2 / 3,487.5` | `971.4 / 695.6 / 1,966.7` | `1,309.4 / 695.6 / 3,240.0` |
| **Retrieval Mean / P50 / P95 (s)** | `3.163 / 3.091 / 3.586` | `4.948 / 3.212 / 11.320` | `2.776 / 2.938 / 3.342` | `3.629 / 3.027 / 5.200` |
| **LLM Mean / P50 / P95 (s)** | `1.430 / 1.377 / 1.872` | `11.149 / 1.224 / 45.994` | `1.190 / 1.083 / 2.168` | `4.590 / 1.244 / 11.101` |
| **TTS Mean / P50 / P95 (ms)** | `824.1 / 832.5 / 1,080.9` | `840.5 / 916.8 / 1,209.9` | `105.7 / 93.0 / 185.6` | `590.1 / 715.2 / 1,144.0` |
| **Total E2E Mean / P50 / P95 (s)** | `5.725 / 5.765 / 6.312` | `19.590 / 8.970 / 54.560` | `5.045 / 4.720 / 6.107` | `10.120 / 5.855 / 25.568` |

*Note:* Hindi mean latency was skewed by two API outlier spikes (`HI-DLG-01` Turn 3 LLM `60.788s` and `HI-DLG-02` Turn 2 retrieval `13.964s`), whereas median Hindi retrieval was `3.212s` and median LLM was `1.224s`.

### 2.2 Complete 18-Turn Dialogue Trace

| Dialogue | Turn | Context Dependency | Rewritten | Top Source | Ret / LLM / TTS / Total | Verdict |
| --- | :---: | --- | --- | --- | ---: | --- |
| **`EN-DLG-01`** | 1 | Seed (*"B.Tech programs..."*) | No | Page 3 (`CONTACT`) | `3.059s / 1.100s / 71.0ms / 5.11s` | PASS |
| **`EN-DLG-01`** | 2 | Coreference (`"its"` → B.Tech tuition) | Yes | Page 15 (`Fee Type Amount`) | `2.972s / 1.067s / 37.4ms / 4.69s` | PASS |
| **`EN-DLG-01`** | 3 | Elision (*"And what about hostel..."*) | Yes | Page 15 (`Fee Type Amount`) | `3.436s / 2.333s / 53.8ms / 6.44s` | PASS |
| **`EN-DLG-02`** | 1 | Seed (*"branch sliding process..."*) | No | Page 6 (`Section 5: Branch Sliding...`) | `2.201s / 1.673s / 115.1ms / 4.67s` | PASS |
| **`EN-DLG-02`** | 2 | Coreference (`"for that"` → branch sliding CPI) | Yes | Page 6 (`Section 5: Branch Sliding...`) | `2.903s / 0.968s / 164.1ms / 4.75s` | PASS |
| **`EN-DLG-02`** | 3 | Follow-up (*"Can I apply if active backlog?"*) | **No** | `None` (`0` contexts) | `2.085s / 0.000s / 192.8ms / 4.61s` | **REFUSAL_EMPTY_CONTEXT** |
| **`HI-DLG-01`** | 1 | Seed (*"minimum attendance..."*) | Yes | Page 3 (`Section 2: Attendance...`) | `2.898s / 0.983s / 1,279.0ms / 8.34s` | PASS |
| **`HI-DLG-01`** | 2 | Anaphora (`"इसमें"` → attendance) | Yes | Page 3 (`Section 2: Attendance...`) | `3.388s / 1.614s / 1,002.5ms / 9.60s` | PASS |
| **`HI-DLG-01`** | 3 | Coreference (`"इसके लिए"` → medical leave) | Yes | Page 3 (`Section 2: Attendance...`) | `3.039s / 60.788s / 272.6ms / 66.64s` | PASS |
| **`HI-DLG-02`** | 1 | Seed (*"CMIT fellowship..."*) | Yes | Page 1 (`M.Tech (DSAI) CMIT...`) | `3.384s / 1.361s / 831.2ms / 8.02s` | PASS |
| **`HI-DLG-02`** | 2 | Coreference (`"इसमें"` → CMIT stipend) | Yes | Page 3 (`M.Tech (DSAI) CMIT...`) | `13.964s / 1.088s / 655.2ms / 18.32s` | PASS |
| **`HI-DLG-02`** | 3 | Anaphora (`"उनकी"` → CMIT tuition waiver) | Yes | Page 9 (`M.Tech (DSAI) CMIT...`) | `3.016s / 1.057s / 1,002.4ms / 6.62s` | PASS |
| **`CG-DLG-01`** | 1 | Seed (*"Chhattisgarh domicile quota..."*) | Yes | Page 3 (`B. Tech. Admissions 2026...`) | `2.975s / 1.326s / 1,120.2ms / 5.78s` | PASS |
| **`CG-DLG-01`** | 2 | Anaphora (`"ओमा"` → CG quota CSE seats) | Yes | Page 9 (`JoSAA/CSAB 2026...`) | `2.853s / 1.162s / 775.3ms / 4.90s` | PASS |
| **`CG-DLG-01`** | 3 | Coreference (`"ओखर बर"` → documents) | Yes | Page 12 (`JoSAA/CSAB 2026...`) | `3.381s / 1.429s / 420.9ms / 5.55s` | PASS |
| **`CG-DLG-02`** | 1 | Seed (*"10-point grading system..."*) | Yes | Page 4 (`Section 3: 10-Point...`) | `2.906s / 1.801s / 857.8ms / 5.93s` | PASS |
| **`CG-DLG-02`** | 2 | Anaphora (`"ओमा"` → min passing grade) | Yes | Page 4 (`Section 3: 10-Point...`) | `3.654s / 0.966s / 807.3ms / 5.75s` | PASS |
| **`CG-DLG-02`** | 3 | Follow-up (*"illness -> make-up exam?"*) | Yes | Page 7 (`Section 6: Academic...`) | `3.208s / 1.896s / 963.1ms / 6.44s` | PASS |

**Failure Insight (`EN-DLG-02` Turn 3):** *"Can I apply if I have an active backlog or F grade?"* bypassed query rewriting (`was_rewritten: False`) because `needs_rewrite` missed the implicit ellipsis of `"branch sliding"`, causing dense retrieval without `"branch sliding"` context to fall below threshold (`0` contexts).
