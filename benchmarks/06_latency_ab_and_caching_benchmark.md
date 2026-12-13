# 06 — Latency A/B Optimization, Query Rewriting & Semantic FAQ Cache Benchmark

Controlled before-vs-after A/B evaluation of voice-RAG latency optimizations (`benchmark_latency_ab.py` / `benchmark_latency_ab_results.json`), warm embedding/retrieval cache probes, and architecture/telemetry of the two-tier `SemanticFaqCache` (`app/faq_cache.py`).

---

## 1. A/B Experiment Design

**Sources:** [`benchmark_latency_ab.py`](../benchmark_latency_ab.py), [`benchmark_latency_ab_results.json`](../benchmark_latency_ab_results.json)

Both arms executed the same **12-query trilingual test suite** (`3` English Turn-1, `3` Hindi Turn-1, `3` Chhattisgarhi Turn-1, `1` Multi-Turn English, `1` Multi-Turn Hindi, `1` Out-of-Scope Hindi) with warmed TLS clients, cleared query-embedding cache per cold run, `4.5s` pacing, and `10s` cooldown:

| Arm | `LLM_LOW_LATENCY_THINKING` | `use_query_rewrite` | `use_crosslingual_turn1` | `use_rerank` |
| --- | --- | --- | --- | --- |
| **Baseline (`WITHOUT_CHANGES`)** | `False` | `True` (rewrote all `9/9` Indic/MT queries) | `False` | `False` |
| **Optimized (`WITH_CHANGES`)** | `True` | `True` | `True` (bypassed Turn-1 rewrite unless rescue needed) | `False` |

---

## 2. Aggregate A/B Latency & Accuracy Comparison (`12 Queries`)

| Metric | Baseline (`WITHOUT_CHANGES`) | Optimized (`WITH_CHANGES`) | Absolute Delta | Relative Change / Speedup |
| --- | ---: | ---: | ---: | --- |
| **Correctness Pass Rate** | **12 / 12** (`100.0%`) | `11 / 12` (`91.7%`)* | `-1` query | `CG-05` rescue miss (see §3) |
| **Avg Query Rewrite Time** | `1,203.5 ms` | **703.2 ms** | `-500.3 ms` | **-41.6%** (`1.71x`) |
| **Avg Retrieval Time** | `1,927.4 ms` | **1,410.8 ms** | `-516.6 ms` | **-26.8%** (`1.37x`) |
| **Avg LLM TTFT** | `1,544.5 ms` | **1,323.0 ms** | `-221.5 ms` | **-14.3%** (`1.17x`) |
| **Avg LLM Total Time** | `2,132.9 ms` | **1,589.7 ms** | `-543.2 ms` | **-25.5%** (`1.34x`) |
| **Avg End-to-End TTFT** | `3,471.8 ms` | **2,733.7 ms** | `-738.1 ms` | **-21.3%** (`1.27x`) |
| **Median End-to-End TTFT** | `3,081.1 ms` | **2,164.2 ms** | `-916.9 ms` | **-29.8%** (`1.42x`) |
| **Avg End-to-End Total** | `4,060.3 ms` | **3,000.4 ms** | `-1,059.9 ms` | **-26.1%** (`1.35x`) |
| **Median End-to-End Total** | `3,190.7 ms` | **2,242.6 ms** | `-948.1 ms` | **-29.7%** (`1.42x`) |

---

## 3. Per-Query A/B Trace (All 12 Queries)

| ID | Lang | Baseline Rewritten | Baseline Ret (ms) | Baseline E2E TTFT / Total (ms) | Opt Rewritten | Opt Ret (ms) | Opt E2E TTFT / Total (ms) | Opt Verdict |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| **`EN-01`** | EN | No (`0.0`) | `585.0` | `2,183.5 / 2,184.9` | No (`0.0`) | `603.4` | `1,959.5 / 2,042.6` | PASS |
| **`EN-04`** | EN | No (`0.0`) | `716.1` | `1,984.7 / 2,246.6` | No (`0.0`) | `639.8` | `2,237.0 / 2,263.6` | PASS |
| **`EN-06`** | EN | No (`0.0`) | `751.6` | `1,457.2 / 1,690.4` | No (`0.0`) | `677.1` | `1,790.2 / 2,000.5` | PASS |
| **`HI-01`** | HI | Yes (`819.8`) | `1,578.8` | `2,985.5 / 3,201.6` | **No (`0.0`)** | **633.9** | `2,338.9 / 3,326.9` | PASS |
| **`HI-02`** | HI | Yes (`1,245.3`) | `1,864.7` | `3,506.2 / 8,142.5` | **No (`0.0`)** | **632.9** | **1,380.4 / 1,977.8** | PASS |
| **`HI-03`** | HI | Yes (`823.2`) | `1,455.3` | `5,494.3 / 5,730.7` | **No (`0.0`)** | **647.9** | **2,091.5 / 2,221.6** | PASS |
| **`CG-01`** | CG | Yes (`828.7`) | `2,322.6` | `5,085.3 / 5,387.2` | **No (`0.0`)** | **630.7** | **3,373.2 / 3,534.0** | PASS |
| **`CG-05`** | CG | Yes (`5,811.8`) | `6,418.0` | `7,378.4 / 7,927.0` | Rescue (`1,739.5`) | `2,977.3` | `4,357.7 / 4,519.6` | **FAIL** (refused)* |
| **`CG-06`** | CG | Yes (`1,692.9`) | `2,327.8` | `3,556.4 / 3,954.7` | **No (`0.0`)** | **638.4** | **1,758.7 / 2,002.0** | PASS |
| **`MT-EN`** | EN | Yes (`1,147.5`) | `1,791.8` | `2,613.4 / 2,696.9` | Yes (`4,518.7`) | `5,229.1` | `6,965.9 / 7,179.0` | PASS (API spike) |
| **`MT-HI`** | HI | Yes (`768.6`) | `1,396.5` | `2,240.6 / 2,380.9` | Yes (`2,180.6`) | `2,817.6` | `3,751.0 / 4,136.7` | PASS |
| **`OOS-HI`** | HI | Yes (`1,304.3`) | `1,920.2` | `3,176.6 / 3,179.8` | **No (`0.0`)** | **800.9** | **800.9 / 800.9** | PASS (instant OOS refusal!) |

*\*Diagnostic on `CG-05` (*"स्कॉलरशिप बर कतेक नंबर लाना पड़ही संगी?"*):* In the Optimized arm, Turn-1 cross-lingual retrieval ran without rewrite (`0 ms`) and triggered a fallback rewrite (`1,739.5 ms`), whose retrieved chunk lacked the explicit scholarship numbers (`12,400`, `6.5`, `60%`), leading the grounded LLM to politely refuse. Meanwhile, `OOS-HI` (*"भारत के प्रधानमंत्री कौन हैं?"*) improved dramatically: Baseline wasted an LLM rewrite + full generation (`3,179.8 ms`), whereas Optimized skipped rewrite and refused directly at the retrieval gate in **`800.9 ms`** (**3.97x faster**).

On clean Turn-1 Indic queries that stayed in single-pass mode (`HI-01`, `HI-02`, `HI-03`, `CG-01`, `CG-06`), **retrieval latency dropped from `1,455 – 2,328 ms` down to `630 – 648 ms`** (~**2.3x–3.7x faster**).

---

## 4. Warm Query-Embedding Cache Check

Measured immediately after the cold A/B run (`warm_cache_check` in `benchmark_latency_ab_results.json`):

| Probe Label | Query Normalization Match | Retrieval Latency | Refused | Top Retrieved Page | Speedup vs. Cold Arm |
| --- | --- | ---: | --- | --- | ---: |
| **`EN-01-exact`** | Exact repeat of `EN-01` | **4.91 ms** | `False` | Page `15` | **122.9x faster** (vs `603.4 ms`) |
| **`EN-01-ws-case`** | Whitespace/case variant | **3.88 ms** | `False` | Page `15` | **155.5x faster** |
| **`HI-01-exact`** | Exact repeat of `HI-01` | **2.86 ms** | `False` | Page `6` | **221.6x faster** (vs `633.9 ms`) |

---

## 5. Two-Tier Semantic FAQ Cache (`app/faq_cache.py`) & Live Fast-Path Telemetry

**Source:** [`app/faq_cache.py`](../app/faq_cache.py) & [`logs/phone_calls/*.jsonl`](../logs/phone_calls/)

| Cache Tier / Parameter | Specification |
| --- | --- |
| **Tier 1 — Curated Academic FAQs** | **`10` high-frequency topics** (`btech_fees`, `hostel_mess_fees`, `btech_seats_quotas`, `btech_eligibility`, `programs_offered`, `campus_location_helpline`, `placements_overview`, `medical_facilities`, `application_fee`, `hostel_curfew_rules`), **`61` trilingual exemplars** (EN / HI / CG), pre-normalized spoken answers with zero raw digits |
| **Tier 2 — Runtime Semantic LRU Cache** | Bounded `OrderedDict` (`max_runtime_entries = 128`, `runtime_ttl_s = 3,600.0 s`) |
| **Lookup Flow & Guards** | 1) O(1) exact normalized key match (`0 ms`); 2) Semantic cosine similarity over warmed unit vectors (`faq_threshold = 0.75`, `runtime_threshold = 0.90`); protected by `needs_rewrite()` (blocks multi-turn follow-ups), `mentions_faculty_name()`, `blocked_keywords`, and `required_any_keywords` |

**Measured Live Phone Bridge Impact (`logs/phone_calls/`):**
- **Semantic Fast-Path Hit (`n = 1`):** `retrieve_ms = 1.3 ms`, `first_audio_ms` (**TTFA**) = **`34.0 ms`** (vs. `98` full-RAG turns averaging **`2,320.8 ms` TTFA**, median **`2,078.5 ms`** — a **`61.1x` median TTFA speedup**).
