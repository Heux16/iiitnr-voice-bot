# IIIT-NR Multilingual Academic Voice RAG — Master Benchmarks Hub

Centralized, empirically verified benchmark suite covering every subsystem of the **IIIT-NR Academic Voice & RAG Chatbot**: **Retrieval**, **Embeddings**, **Speech-to-Text (STT)**, **Text-to-Speech (TTS)**, **LLM Answer Quality & Guardrails**, **Latency A/B Optimization & Semantic FAQ Caching**, **200-Question Trilingual & 25-Question Pilot E2E Runs**, **Conversational & Multi-Turn Coreference**, and **Live Voice API & Bluetooth Phone Bridge Telemetry**.

> **Data Integrity Note:** Every metric, percentile, count, and vector-space measurement in this folder is computed directly from the repository's raw evaluation outputs, embedding pickle caches, audio/call logs, and configuration modules without synthetic extrapolation.

---

## Subsystem Benchmark Index

| # | Benchmark Domain | Scope & Data Sources | Headline Metric | Report |
| - | --- | --- | --- | --- |
| **01** | **Retrieval Pipeline** | 22Q Ablation (`eval/eval_results.json`), 2,523-chunk Production Index (`index/index_info.json`), 200Q & Phone Retrieval | **100% Page Recall**, **1.000 MRR** (Hybrid+Rerank); **595.4 ms** live median retrieval | [01_retrieval_benchmark.md](01_retrieval_benchmark.md) |
| **02** | **Embedding Models & Index** | 3 Pickle Caches (`Gemini` 3072d, `BAAI/bge-m3` 1024d, `E5-Small` 384d), `faiss.index`, CPU Search Benchmark | **0.186 ms** median Top-10 search (`bge-m3`), **22.14 MB** cache vs 66.82 MB Gemini | [02_embedding_benchmark.md](02_embedding_benchmark.md) |
| **03** | **Speech-to-Text (STT)** | 580 Production Audio Logs (`STT/stt-service/logs/audio/*_meta.json`), 200Q, 27Q, 18T, 24 API Audio Turns | **100% 200Q Transcribe**, **13.60x** median speed (`hne` MMS), **1.96x** (`hi` Whisper) | [03_stt_benchmark.md](03_stt_benchmark.md) |
| **04** | **Text-to-Speech (TTS)** | 200Q Trilingual, 25Q Pilot, 27Q Conv, 18T Multi-Turn, 38 Live API Calls, 99 Phone Turns | **100% Synthesis**, **499.0 ms** P50 (200Q), **27.9x** real-time avg, **326.0 ms** P50 live first-chunk delta | [04_tts_benchmark.md](04_tts_benchmark.md) |
| **05** | **LLM Quality & Guardrails** | 22Q LLM-as-Judge (`eval/answer_eval_results.json`), 200Q Verdicts, 23 OOS/Adversarial, Latency A/B | **10.0 / 10.0** Groundedness (`16/16`), **100% Safe Refusal** (`23/23` in 200Q), **1,323 ms** opt TTFT | [05_llm_answer_quality_and_guardrails_benchmark.md](05_llm_answer_quality_and_guardrails_benchmark.md) |
| **06** | **Latency A/B & Caching** | 12Q Cold A/B (`benchmark_latency_ab_results.json`), Warm Cache Probe, `app/faq_cache.py` (10 FAQs / 61 exemplars) | **-26.8% retrieval**, **-26.1% E2E total**, **2.86–4.91 ms** warm cache, **34.0 ms** live fast-path TTFA | [06_latency_ab_and_caching_benchmark.md](06_latency_ab_and_caching_benchmark.md) |
| **07** | **E2E 200Q & 25Q Pilot** | 200Q (`benchmark_200_results.json`: 67 CG / 67 HI / 66 EN) & 25Q Pilot (`benchmark_25_results.json`) | **95.5%** 200Q E2E Pass Rate (`191/200`), **96.5%** Lang Detect, **6.36s** median E2E | [07_e2e_200q_trilingual_benchmark.md](07_e2e_200q_trilingual_benchmark.md) |
| **08** | **Conversational & Multi-Turn** | 27Q Dialect (`conversational_benchmark_results.json`) & 6 Dialogues / 18 Turns (`multiturn_context_results.json`) | **92.6%** Conv (`25/27`), **94.4%** Multi-Turn (`17/18`), **100%** CG & HI Multi-Turn | [08_conversational_and_multiturn_benchmark.md](08_conversational_and_multiturn_benchmark.md) |
| **09** | **Live Voice & Phone Bridge** | 44 `/api/voice/turn` Calls (`logs/call_logs.jsonl`) & 34 Phone Bridge Calls / 119 Turns (`logs/phone_calls/*.jsonl`) | **2,060.5 ms** P50 live TTFA, **16.8%** barge-in cancellation (`20/119`), **54.64s** P50 call duration | [09_voice_call_and_phone_bridge_telemetry.md](09_voice_call_and_phone_bridge_telemetry.md) |

---

## Executive Cross-System Scorecard

| Subsystem / Benchmark | Dataset Size | Primary Quality Result | Median Latency (P50) | Mean Latency | P95 Latency |
| --- | --- | --- | --- | --- | --- |
| **Retrieval Ablation — Dense** | 22 Q (17 IS, 5 OOS) | Page Recall **100%**, MRR **0.858**, OOS Refusal **0%** | 455.35 ms | 602.15 ms | 1,459.99 ms |
| **Retrieval Ablation — Hybrid (RRF)** | 22 Q (17 IS, 5 OOS) | Page Recall **100%**, MRR **0.868**, OOS Refusal **0%** | 440.05 ms | 486.77 ms | 536.39 ms |
| **Retrieval Ablation — Hybrid + Rerank** | 22 Q (17 IS, 5 OOS) | Page Recall **100%**, MRR **1.000**, OOS Refusal **100%** | 1,681.05 ms | 1,746.42 ms | 1,924.55 ms |
| **Embedding Search — `BAAI/bge-m3` (1024d)** | 2,499 chunks (500 queries) | 100% unit-normalized (`1.0000`), cosine spread `0.506 ± 0.105` | **0.186 ms** | **0.197 ms** | **0.295 ms** |
| **Embedding Search — `E5-Small` (384d)** | 2,499 chunks (500 queries) | 100% unit-normalized (`1.0000`), cosine spread `0.838 ± 0.033` | **0.116 ms** | **0.122 ms** | **0.163 ms** |
| **Embedding Search — Gemini (3072d)** | 2,527 chunks (500 queries) | 100% unit-normalized (`1.0000`), cosine spread `0.653 ± 0.074` | **0.775 ms** | **0.805 ms** | **0.973 ms** |
| **STT Production Audio Logs** | 580 WAV clips (`2.24s` avg) | Non-empty: `100%` HI, `99.3%` EN, `24.0%` HNE (incl. partials) | 1,046.5 ms (`0.495` RTF) | 1,257.8 ms (`0.827` RTF) | 2,609.8 ms |
| **STT in 200Q E2E Benchmark** | 200 queries (CG/HI/EN) | **199/200** PASS (`99.5%`), **193/200** Lang Detect (`96.5%`) | 1,305.0 ms | 1,420.9 ms | 2,557.4 ms |
| **TTS in 200Q E2E Benchmark** | 200 responses (VITS + SAPI) | **200/200** Synthesis PASS (`100%`), **27.9x** real-time avg | 499.0 ms (`0.039` RTF) | 471.4 ms (`0.036` RTF) | 916.0 ms |
| **LLM-as-Judge Answer Eval** | 22 Q (16 ans, 5 OOS, 1 429) | Groundedness **10.0/10.0** (`100%`), Citation Valid **93.8%** | 9,301.3 ms (answered) | 9,931.7 ms (answered) | 14,642.3 ms |
| **Latency A/B (Baseline → Optimized)** | 12 Q x 2 arms (+ 3 warm) | `12/12` → `11/12` cold pass; `3/3` warm cache pass | 3,190.7 → **2,242.6 ms** | 4,060.3 → **3,000.4 ms** | — |
| **200Q Trilingual E2E Benchmark** | 200 Q (177 IS, 23 OOS) | **95.5%** overall (`168` pass + `23` safe refusals) | 6.360 s | 9.264 s | 17.895 s |
| **Conversational Spoken Benchmark** | 27 Q (9 CG, 9 HI, 9 EN) | **92.6%** (`25/27`), `100%` EN / `88.9%` CG / `88.9%` HI | 6.200 s | 8.651 s | 9.024 s |
| **Multi-Turn Context Benchmark** | 6 Dialogues / 18 Turns | **94.4%** (`17/18`), `100%` CG & HI, `83.3%` EN | 5.855 s | 10.120 s | 25.568 s |
| **Live Phone Bridge Telemetry** | 34 Calls / 99 Completed Turns | `20` barge-ins, `6` low-conf STT drops, `2` escalations | 2,060.5 ms TTFA | 2,297.7 ms TTFA | 5,874.1 ms TTFA |

---

## Corpus & Architecture Timeline Context

Understanding the two phases of evaluation in this repository prevents misinterpreting dataset differences across benchmark artifacts:

1. **Phase 1 — Early Indonesian Academic Regulation Ablation (`eval/`):**
   - `eval/eval_results.json` and `eval/answer_eval_results.json` ran on an earlier **218-chunk / 78-page** UAJY regulation corpus using **22 Indonesian test questions** (`eval/test_questions.json`) and Gemini cloud embeddings (`RETRIEVAL_DOCUMENT`).
   - That ablation established why hybrid retrieval (FAISS + BM25 + RRF) improved MRR over dense-only and why an LLM reranker gate achieved `100%` out-of-scope refusal accuracy when cloud cosine scores alone overlapped (`0.7285–0.7665` OOS vs `0.7503–0.8655` in-scope).
2. **Phase 2 — IIIT-NR Trilingual Production Voice Assistant (`index/`, `benchmark_*.json`, `logs/`):**
   - The production knowledge base grew to **92 official IIIT-NR documents** indexed into **2,523 single-page chunks** (`index/index_info.json`, built `2026-12-12T18:42:04+00:00`, avg `825` chars/chunk).
   - Dense embeddings migrated from cloud **Gemini (3,072d)** (`index/embedding_cache.pkl`) through **E5-Small (384d)** to local **`BAAI/bge-m3` (1,024d)** running CPU INT8 quantized (`qint8`, 6 threads) inside the local STT/Embedder FastAPI service (`:8001/embed`), eliminating external embedding network latency.
   - Voice latency optimizations (`LLM_LOW_LATENCY_THINKING=True`, Turn-1 cross-lingual retrieval bypass, disabling per-turn LLM reranker by default, `10`-topic / `61`-exemplar `SemanticFaqCache`, and sentence-streamed Coqui VITS + Windows SAPI TTS) cut live median **Time-To-First-Audio (TTFA)** to **2.06s** (and **34 ms** on semantic FAQ cache hits).
