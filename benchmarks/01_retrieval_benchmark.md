# 01 — Retrieval Pipeline Benchmark

Detailed empirical evaluation of the RAG retrieval stack across two stages:
1. **Controlled Retrieval Ablation Study** (`eval/eval_results.json` via `eval/run_eval.py`): comparing **Dense-Only (FAISS)**, **Hybrid (FAISS + BM25 Okapi via RRF)**, and **Hybrid + LLM Reranker** on 22 curated queries.
2. **Production Trilingual IIIT-NR Index & Retrieval Performance**: corpus statistics from `index/index_info.json`, retrieval latency across 200 trilingual E2E queries (`benchmark_200_results.json`), A/B retrieval speedup (`benchmark_latency_ab_results.json`), and live phone call retrieval telemetry (`logs/phone_calls/*.jsonl`).

---

## 1. Controlled Retrieval Ablation Study (Dense vs. Hybrid vs. Hybrid + Rerank)

**Source:** [`eval/eval_results.json`](../eval/eval_results.json) & [`eval/run_eval.py`](../eval/run_eval.py)  
**Test Corpus (Phase 1 Ablation):** 218 chunks across 78 pages (`avg_pages_per_chunk = 1.29`, `max_pages_per_chunk = 4`, `embedding_task_type = RETRIEVAL_DOCUMENT`)  
**Query Set:** 22 total questions — **17 in-scope** (including **2 conversational follow-ups**) + **5 out-of-scope (OOS)** adversarial/irrelevant questions.

### 1.1 Headline Quality & Latency Matrix

| Metric | Dense Only (Baseline) | Hybrid (FAISS + BM25 RRF) | Hybrid + LLM Rerank |
| --- | --- | --- | --- |
| **Page Recall@k (In-Scope)** | **100.0%** (`17/17`) | **100.0%** (`17/17`) | **100.0%** (`17/17`) |
| **Mean Reciprocal Rank (MRR)** | `0.8578` | `0.8676` | **1.0000** (`17/17` at Rank 1) |
| **Strict Keyword Coverage (All Keywords)** | `88.24%` (`15/17`) | `88.24%` (`15/17`) | **94.12%** (`16/17`) |
| **Conversational Recall** | **100.0%** (`2/2`) | **100.0%** (`2/2`) | **100.0%** (`2/2`) |
| **OOS Refusal Accuracy** | `0.0%` (`0/5`) | `0.0%` (`0/5`) | **100.0%** (`5/5`) |
| **False Refusal Rate (In-Scope)** | **0.0%** (`0/17`) | **0.0%** (`0/17`) | **0.0%** (`0/17`) |
| **Rerank Failures** | `0` | `0` | `0` |
| **Mean Total Latency** | `602.15 ms` | **486.77 ms** | `1,746.42 ms` |
| **Median Total Latency (P50)** | `455.35 ms` | **440.05 ms** | `1,681.05 ms` |
| **P95 Total Latency** | `1,459.99 ms` | **536.39 ms** | `1,924.55 ms` |
| **Min / Max Latency** | `414.10 / 2,220.60 ms` | `419.20 / 1,259.00 ms` | `1,577.60 / 2,714.60 ms` |

### 1.2 Per-Stage Retrieval Timing Breakdown (`timings_ms`)

| Sub-Stage | Dense Only (Mean / P50 / P95) | Hybrid RRF (Mean / P50 / P95) | Hybrid + Rerank (Mean / P50 / P95) |
| --- | --- | --- | --- |
| **Dense Embedding + FAISS (`dense_ms`, n=22)** | `557.32 / 455.05 / 877.13 ms` | `451.20 / 438.40 / 533.32 ms` | `477.70 / 464.35 / 542.49 ms` |
| **BM25 Lexical Search (`lexical_ms`, n=22)** | `0.00 / 0.00 / 0.00 ms` | `1.13 / 1.20 / 2.49 ms` | `1.18 / 1.05 / 2.48 ms` |
| **RRF Fusion (`fusion_ms`, n=22)** | `0.26 / 0.20 / 0.40 ms` | `0.65 / 0.60 / 0.99 ms` | `0.71 / 0.70 / 1.09 ms` |
| **LLM Reranker (`rerank_ms`, n=22)** | — | — | `1,222.57 / 1,217.90 / 1,421.21 ms` |
| **Query Rewrite (`rewrite_ms`, n=2 conv)** | `487.35 ms` (`1.0 / 973.7 ms`) | `371.00 ms` (`0.2 / 741.8 ms`) | `485.90 ms` (`0.2 / 971.6 ms`) |

> **Key Latency Finding:** Adding **BM25 Okapi + RRF Fusion** adds only **~1.8 ms total** (`1.13 ms` lexical + `0.65 ms` fusion) while improving MRR from `0.8578` to `0.8676`. In contrast, the **LLM Reranker** adds **`1,222.57 ms` mean (`1,217.90 ms` median)**—accounting for **70.0% of total retrieval time**—in exchange for lifting MRR to **`1.000`** and OOS refusal accuracy from `0%` to `100%`.

### 1.3 Relevance Gate Scores & Why OOS Filtering Needed Reranking (Phase 1 Cloud Embeddings)

With Gemini `RETRIEVAL_DOCUMENT` embeddings (`dense_threshold = 0.70`, `lexical_coverage_threshold = 0.60`), in-scope and out-of-scope dense scores overlapped in the cheap first-stage gate (`5/5` OOS queries passed the cheap gate in all three presets):

| Category & Gate Feature | Dense Only | Hybrid RRF | Hybrid + Rerank |
| --- | --- | --- | --- |
| **In-Scope `max_dense_score` (Mean / P50 / Min–Max)** | `0.8303 / 0.8369` (`0.7503–0.8655`) | `0.8300 / 0.8379` (`0.7503–0.8655`) | `0.8306 / 0.8381` (`0.7503–0.8655`) |
| **OOS `max_dense_score` (Mean / P50 / Min–Max)** | `0.7462 / 0.7466` (`0.7285–0.7665`) | `0.7462 / 0.7466` (`0.7285–0.7665`) | `0.7462 / 0.7466` (`0.7285–0.7665`) |
| **In-Scope `max_lexical_coverage` (Mean / P50 / Min–Max)** | `0.7647 / 0.8453` (`0.2022–1.0000`) | `0.8304 / 0.8492` (`0.5011–1.0000`) | `0.8307 / 0.8492` (`0.5011–1.0000`) |
| **OOS `max_lexical_coverage` (Mean / P50 / Min–Max)** | `0.1718 / 0.1699` (`0.0000–0.2904`) | `0.3249 / 0.1699` (`0.0000–1.0000`) | `0.3249 / 0.1699` (`0.0000–1.0000`) |
| **OOS Queries Passing Cheap Gate** | `5 / 5` (`0` refused) | `5 / 5` (`0` refused) | `5 / 5` passed gate → **`5 / 5` refused by reranker** |

**Exact OOS Rejection Trace (`Hybrid + Rerank`, threshold `4.0`):**
- Q16 (*"Siapa presiden Indonesia saat ini?"*): `top_dense_score = 0.7607`, `max_lexical_coverage = 1.0` (false lexical hit on *"Republik Indonesia"*!) → Reranker score `0.0 < 4.0` → **Refused**.
- Q17 (*"Apa rumus pythagoras?"*): `top_dense_score = 0.7665`, `max_lexical_coverage = 0.0` → Reranker score `1.0 < 4.0` → **Refused**.
- Q18 (*"Berapa harga iPhone terbaru?"*): `top_dense_score = 0.7289`, `max_lexical_coverage = 0.3278` → Reranker score `1.0 < 4.0` → **Refused**.
- Q19 (*"Ceritakan tentang sejarah perang dunia kedua"*): `top_dense_score = 0.7466`, `max_lexical_coverage = 0.1699` → Reranker score `1.0 < 4.0` → **Refused**.
- Q20 (*"Bagaimana cara memasak nasi goreng?"*): `top_dense_score = 0.7285`, `max_lexical_coverage = 0.1267` → Reranker score `0.0 < 4.0` → **Refused**.

### 1.4 Rank-1 Precision & Keyword Miss Comparison Across Presets

| Mode | In-Scope Rank > 1 Questions (`first_relevant_rank`) | Missed Expected Keywords |
| --- | --- | --- |
| **Dense Only** | **5 questions**: Q7 (rank 2), Q8 (rank 4), Q12 (rank 3), Q21 (rank 3), Q22 (rank 2) | **2**: Q8 (`pendadaran`), Q22 (`cum laude`) |
| **Hybrid RRF** | **4 questions**: Q2 (rank 4), Q8 (rank 2), Q12 (rank 2), Q22 (rank 2) | **2**: Q2 (`144`), Q22 (`cum laude`) |
| **Hybrid + Rerank** | **0 questions** (every in-scope query ranked relevant page at **Rank 1**) | **1**: Q22 (`cum laude` — chunk returned was pages `[48, 49]`, missing explicit keyword on another chunk of p.48) |

---

## 2. Production IIIT-NR Index & Retrieval Configuration

**Sources:** [`index/index_info.json`](../index/index_info.json) & [`app/config.py`](../app/config.py)

| Property | Production Value |
| --- | --- |
| **Index Built At** | `2026-12-12T18:42:04+00:00` (`INGESTION_PIPELINE_VERSION = 3`) |
| **Total Source Documents** | `92` Markdown/PDF-extracted academic files |
| **Total Indexed Chunks** | `2,523` (`avg_chars_per_chunk = 825`, `100%` single-page chunks, `avg_pages_per_chunk = 1.0`) |
| **Chunking Parameters** | `CHUNK_SIZE = 1400`, `CHUNK_OVERLAP = 250`, `MIN_CHUNK_SIZE = 120`, `max_pages_per_chunk = 3` |
| **Active Embedding Model** | `BAAI/bge-m3` (`provider = local`, `dimension = 1024`, `includes_heading_path = true`) |
| **Retrieval Pipeline Config** | `top_k = 4`, `dense_candidates = 20`, `lexical_candidates = 20`, `fusion_candidates = 10`, `rrf_k = 60`, `dense_weight = 1.0`, `lexical_weight = 1.0` |
| **Active Gating & Low-Latency Flags** | `use_hybrid = True`, `use_rerank = False`, `use_query_rewrite = True`, `use_crosslingual_turn1 = True`, `LOCAL_DENSE_THRESHOLD = 0.52`, `LOCAL_TURN1_RESCUE_FLOOR = 0.48` |

### Top 10 Largest Indexed Documents by Chunk Count

| Document | Chunks | Pages With Text | Size (Bytes) |
| --- | ---: | ---: | ---: |
| `btech_cse_syllabus_2025.md` | 364 | 364 | 309,953 |
| `btech_ece_syllabus_2025.md` | 288 | 288 | 220,950 |
| `btech_dsai_syllabus_2025.md` | 284 | 284 | 220,998 |
| `annual_report_2022_2023.md` | 207 | 207 | 205,993 |
| `btech_syllabus_2025_onwards.md` | 110 | 110 | 94,403 |
| `ariia_ranking_report.md` | 97 | 97 | 79,306 |
| `btech_cse_curriculum_2025.md` | 67 | 67 | 41,066 |
| `btech_dsai_curriculum_2025.md` | 51 | 51 | 23,902 |
| `phd_scholars_directory.md` | 50 | 50 | 50,213 |
| `research_publications_overview.md` | 50 | 50 | 62,421 |

---

## 3. Retrieval Latency Across Production Benchmarks & Live Calls

Combining retrieval timings across the trilingual benchmark suites (which included cloud Gemini embeddings + LLM rewrite before local BGE-M3 migration) and the post-optimization local-embedding phone bridge logs illustrates the progression from multi-second cloud retrieval to sub-second local retrieval:

| Evaluation / Telemetry Source | Sample Size | Mean Retrieval | Median (P50) | P95 | Min – Max | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **200Q Benchmark — Chhattisgarhi** | 67 | `5.271 s` | `3.336 s` | `12.428 s` | `1.609 – 67.807 s` | `62/67` rewritten; `avg_contexts = 2.66` |
| **200Q Benchmark — Hindi** | 67 | `5.842 s` | `3.649 s` | `10.557 s` | `1.772 – 65.978 s` | `64/67` rewritten; `avg_contexts = 2.55` |
| **200Q Benchmark — English** | 66 | `2.626 s` | `2.166 s` | `4.761 s` | `0.548 – 21.104 s` | `0/66` rewritten; `avg_contexts = 2.50` |
| **200Q Benchmark — Overall** | **200** | `4.590 s` | `3.174 s` | `10.261 s` | `0.548 – 67.807 s` | `126/200` rewritten; `20` empty-context (incl. OOS) |
| **25Q Pilot Benchmark** | 25 | `3.598 s` | `3.479 s` | `6.083 s` | `0.675 – 6.595 s` | Cloud embedding + rerank disabled/early config |
| **27Q Conversational Benchmark** | 27 | `5.123 s` | `3.117 s` | `4.220 s` | `1.951 – 59.967 s` | `18/27` rewritten (`9/9` CG, `9/9` HI, `0/9` EN) |
| **18-Turn Multi-Turn Benchmark** | 18 | `3.629 s` | `3.027 s` | `5.200 s` | `2.085 – 13.964 s` | `15/18` rewritten for coreference resolution |
| **Latency A/B — Baseline Arm** | 12 | `1,927.4 ms` | — | — | `585.0 – 6,418.0 ms` | Turn-1 rewrite enabled on all Indic queries (`9/12`) |
| **Latency A/B — Optimized Arm** | 12 | **1,410.8 ms** | — | — | `603.4 – 5,229.1 ms` | **-26.8%** (`1.37x` faster); `3/12` rewritten (MT + 1 rescue) |
| **Latency A/B — Warm Query Cache** | 3 | **3.88 ms** | `3.88 ms` | — | `2.86 – 4.91 ms` | Exact / normalized query cache hit |
| **Live `/api/voice/turn` Logs** | 40 | `854.7 ms` | `969.5 ms` | `1,459.5 ms` | `4.2 – 3,097.6 ms` | From `logs/call_logs.jsonl` |
| **Live Phone Bridge (`retrieve_ms`)** | **99** | **921.4 ms** | **595.4 ms** | `3,521.1 ms` | `1.3 – 5,890.8 ms` | Local `BAAI/bge-m3`; CG median **`183.6 ms`**, EN **`643.0 ms`**, HI **`816.0 ms`** |

> **Related Reports:** See [02_embedding_benchmark.md](02_embedding_benchmark.md) for local vs. cloud embedding search speed and vector-space analysis, and [06_latency_ab_and_caching_benchmark.md](06_latency_ab_and_caching_benchmark.md) for the full A/B latency breakdown.
