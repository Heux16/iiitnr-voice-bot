# 02 — Embedding Models & Vector Index Benchmark

Empirical comparison and offline vector-space benchmark of the **three embedding models** preserved in `index/` (`gemini-embedding` 3072d, `BAAI/bge-m3` 1024d, and `intfloat/multilingual-e5-small` 384d), alongside production local-embedder configuration (`app/local_embedder.py`, `STT/stt-service/src/embedder.py`) and end-to-end retrieval gating impact.

---

## 1. Cached Embedding Artifact Inventory & Storage Footprint

**Sources:** [`index/embedding_cache.pkl`](../index/embedding_cache.pkl), [`index/embedding_cache_BAAI_bge-m3.pkl`](../index/embedding_cache_BAAI_bge-m3.pkl), [`index/embedding_cache_intfloat_multilingual-e5-small.pkl`](../index/embedding_cache_intfloat_multilingual-e5-small.pkl), [`index/faiss.index`](../index/faiss.index), [`index/index_info.json`](../index/index_info.json)

| Embedding Model | Role in Project | Cache File | Cache Size | Entries | Vector Dim | FP32 Matrix RAM | FP16 Matrix RAM | Size vs. Gemini |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Google Gemini (`gemini-embedding-001` / `2`)** | Legacy cloud API embedding | `embedding_cache.pkl` | `66.82 MB` (`70,070,707 B`) | `2,527` | `3,072` | `29.61 MB` | `14.81 MB` | `1.00x` |
| **`BAAI/bge-m3` (Active Production)** | Local CPU INT8 multilingual (`:8001/embed`) | `embedding_cache_BAAI_bge-m3.pkl` | `22.14 MB` (`23,216,417 B`) | `2,499` | `1,024` | `9.76 MB` | `4.88 MB` | **3.02x smaller** |
| **`intfloat/multilingual-e5-small`** | Local lightweight candidate | `embedding_cache_intfloat_multilingual-e5-small.pkl` | `8.41 MB` (`8,815,199 B`) | `2,499` | `384` | `3.66 MB` | `1.83 MB` | **7.95x smaller** |

- **Active FAISS Index (`index/faiss.index`):** `9.86 MB` (`10,334,253 bytes`), storing `2,523` `1,024`-dimensional `BAAI/bge-m3` vectors in `IndexFlatIP` (`~9.86 MB` matches `2,523 × 1,024 × 4 bytes = 10,334,208 B` + `45 B` FAISS header).
- **Shared SHA-256 Chunk Keys:** All three caches share **`2,499` identical chunk hashes**, allowing direct apples-to-apples vector-space and nearest-neighbor comparison across models.

---

## 2. Offline Vector-Space & Exact Top-10 Search Benchmark

Measured directly over the three cached float32 matrices in Python/NumPy (`C:\Python314\python.exe`, `numpy 2.5.2`), using fixed random seed `42`:
- **Normalization check:** L2 norm across all vectors in each cache.
- **Cosine spread (anisotropy) check:** 5,000 random distinct chunk pairs per model.
- **Exact Top-10 search latency:** 100 warmup queries followed by **500 timed single-query exact inner-product + `argpartition` Top-10 searches** over the full cached matrix on CPU.

### 2.1 Vector Geometry & CPU Search Latency Results

| Model | L2 Norm (Min / Mean / Max) | Random-Pair Cosine Mean ± Std | Random-Pair Cosine Median / P95 | Search Mean (ms) | Search Median P50 (ms) | Search P95 (ms) | Search Min–Max (ms) | Speedup vs. 3072d (P50) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemini (`3072d`, `N=2,527`)** | `1.000000 / 1.000000 / 1.000000` | `0.6525 ± 0.0740` | `0.6336 / 0.7915` | `0.8047 ms` | `0.7747 ms` | `0.9726 ms` | `0.6864 – 3.2338 ms` | `1.00x` |
| **`BAAI/bge-m3` (`1024d`, `N=2,499`)** | `1.000000 / 1.000000 / 1.000000` | **`0.5055 ± 0.1053`** | **`0.4877 / 0.6985`** | `0.1969 ms` | **0.1860 ms** | `0.2950 ms` | `0.1336 – 0.5489 ms` | **4.17x faster** |
| **`E5-Small` (`384d`, `N=2,499`)** | `1.000000 / 1.000000 / 1.000000` | `0.8382 ± 0.0331` | `0.8361 / 0.8948` | `0.1217 ms` | **0.1158 ms** | `0.1629 ms` | `0.0778 – 0.3602 ms` | **6.69x faster** |

### 2.2 Key Vector Geometry Insights (Why `BAAI/bge-m3` Was Chosen for Production)

1. **Superior Semantic Contrast & Dynamic Range:**
   - `E5-Small (384d)` exhibits extreme anisotropy on this academic corpus: random unrelated chunk pairs average **`0.8382`** cosine similarity with a narrow standard deviation (`0.0331`), compressing relevant vs. irrelevant scores into a tight band (`0.84–0.92`).
   - `Gemini (3072d)` sits in the middle (`0.6525 ± 0.0740`), which explains why out-of-scope queries in Phase 1 scored `0.7285–0.7665` and slipped past the `0.70` dense gate (see [01_retrieval_benchmark.md](01_retrieval_benchmark.md)).
   - **`BAAI/bge-m3 (1024d)` has the widest, healthiest separation (`0.5055 ± 0.1053`, P95 `0.6985`)**—a **`0.333` lower random baseline** than `E5-Small` and **`0.147` lower** than Gemini. That clean separation enables a much sharper local threshold (`LOCAL_DENSE_THRESHOLD = 0.52`, `LOCAL_TURN1_RESCUE_FLOOR = 0.48`) without false positives.
2. **Sub-Millisecond Index Search:**
   - Exact inner-product search over `2,499` 1024d chunks takes **`0.186 ms` median** (`0.295 ms` P95)—over **4.1x faster** than 3072d vectors and negligible compared to query encoding or LLM generation.

---

## 3. Cross-Model Nearest-Neighbor Agreement (Recall@10 / Jaccard@10)

Evaluated over **200 randomly sampled shared chunks** (seed `42`) across the **2,499 common corpus keys**, measuring how often two embedding models retrieve the same Top-10 neighbors (excluding self):

| Model Pair | Common Keys | Sample Queries | Mean Top-10 Overlap | Median Top-10 Overlap | Mean Jaccard@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Gemini (`3072d`) vs. `BAAI/bge-m3` (`1024d`)** | `2,499` | `200` | `55.35%` (`5.54 / 10`) | `60.0%` (`6 / 10`) | `0.4059` |
| **Gemini (`3072d`) vs. `E5-Small` (`384d`)** | `2,499` | `200` | `54.15%` (`5.42 / 10`) | `50.0%` (`5 / 10`) | `0.3907` |
| **`BAAI/bge-m3` (`1024d`) vs. `E5-Small` (`384d`)** | `2,499` | `200` | **59.10%** (`5.91 / 10`) | **60.0%** (`6 / 10`) | **0.4452** |

---

## 4. Production Local Embedder Configuration & Runtime Behavior

**Sources:** [`app/config.py`](../app/config.py), [`app/local_embedder.py`](../app/local_embedder.py), [`STT/stt-service/src/embedder.py`](../STT/stt-service/src/embedder.py), [`STT/stt-service/src/config.py`](../STT/stt-service/src/config.py)

| Parameter | Value | Engineering Purpose |
| --- | --- | --- |
| **`EMBEDDING_PROVIDER`** | `local` (`BAAI/bge-m3`) | Replaces cloud Gemini API embedding (`~850 ms` network RTT) with local `/embed` |
| **Host Endpoint** | `http://127.0.0.1:8001/embed` (`PRELOAD_EMBEDDER = True`) | Preloaded inside `STT/stt-service` so weights remain hot in RAM |
| **Execution Device & Quantization** | `cpu`, `qint8` (`EMBED_CPU_INT8 = True`), `6` threads | Preserves RTX GPU VRAM (~4.5 GB) strictly for Whisper Turbo, MMS-1B, and Coqui VITS |
| **Pooling & Prefix Strategy** | BGE-M3: normalized CLS (`hidden[:, 0]`); E5: masked mean + `query:`/`passage:` | Unit-normalized FP32 vectors matching `IndexFlatIP` cosine similarity |
| **Token Truncation** | `EMBED_QUERY_MAX_LENGTH = 128` (queries), `512` (passages) | Cuts CPU self-attention cost on short voice queries |
| **Thresholds & Fallback** | `LOCAL_DENSE_THRESHOLD = 0.52`, `LOCAL_TURN1_RESCUE_FLOOR = 0.48` | Falls back to in-process Transformers if HTTP `/embed` is unreachable |
| **Cloud Baseline Comparison** | `~850 ms` cloud query embedding (`VOICE_AGENT_HANDOVER.md`) | Live phone bridge (`logs/phone_calls/`) with local `bge-m3` + BM25 achieves **`595.4 ms`** median end-to-end retrieval (`183.6 ms` CG median) |
