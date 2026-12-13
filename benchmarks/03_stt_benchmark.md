# 03 — Speech-to-Text (STT) Benchmark

Comprehensive performance, latency, Real-Time Factor (RTF), language routing, and reliability evaluation of the **dual-engine local GPU STT microservice** (`STT/stt-service` on Port `8001`), combining **Faster-Whisper `large-v3-turbo`** (`int8_float16` CUDA) and **Meta MMS `facebook/mms-1b-all` (`hne` Chhattisgarhi adapter, `float16` CUDA)** with Silero VAD.

---

## 1. Dual-Engine STT Architecture & Configuration

**Sources:** [`STT/stt-service/src/config.py`](../STT/stt-service/src/config.py), [`STT/stt-service/src/asr.py`](../STT/stt-service/src/asr.py)

| Setting | Production Value | Notes |
| --- | --- | --- |
| **Primary Engine (`auto` / `hi` / `en`)** | `faster-whisper` (`large-v3-turbo`, `cuda`, `int8_float16`) | Greedy decoding (`ASR_BEAM_SIZE = 1`, `ASR_FINAL_BEAM_SIZE = 1`), temp `[0.0, 0.2]` |
| **Chhattisgarhi Engine (`hne`)** | `facebook/mms-1b-all` (`hne` adapter, `cuda`, `float16`) | Preloaded & warmed at startup (`PRELOAD_MMS = True`) to eliminate 49s cold-start |
| **Audio Input Contract** | `16,000 Hz`, mono, 16-bit PCM; VAD frame `32 ms` (512 samples) | Auto-resamples `22,050 / 44,100 / 48,000 Hz` inputs |
| **Endpointing & VAD** | `VAD_THRESHOLD = 0.35`, `END_OF_SPEECH_SILENCE_MS = 850` | Client-trimmed utterances pass `vad_filter=False` to skip redundant Silero pass |
| **Domain Biasing & Cleanup** | Custom `initial_prompt` + `hotwords` + `normalize_spoken_acronyms()` | Maps *"Triple IT"* / *"प्रिबल IIT"* → `IIIT`, rejoins detached Devanagari matras (`clean_mms_devanagari`) |
| **Hallucination & Confidence Gates** | `NO_SPEECH_PROB_THRESHOLD = 0.6`, `MIN_FINAL_AUDIO_MS = 300` | Strips known Whisper silence hallucinations (`"Thank you"`, `"Subtitles by"`, etc.) |

---

## 2. Production Audio Telemetry Benchmark (`580` Logged Utterances)

**Source:** `580` JSON metadata logs in [`STT/stt-service/logs/audio/`](../STT/stt-service/logs/audio/) recorded between **`2026-11-06T23:50:49`** and **`2026-12-11T09:26:57`** (`1,301.80` total audio seconds / `21.7 minutes` of audio; `729.53s` total GPU inference time).

### 2.1 Inference Latency, Real-Time Factor (RTF) & Confidence by Detected Language

| Detected Language (Engine) | Utterances | Non-Empty Transcripts | Inference Mean (ms) | Inference P50 (ms) | Inference P95 (ms) | Inference Min–Max (ms) | Audio Dur Mean / P50 (s) | RTF Mean / P50 | Median Speedup | Confidence Mean / P50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Hindi (`hi`, Whisper)** | `268` | `268` (`100.0%`) | `1,736.6 ms` | `1,625.0 ms` | `3,091.6 ms` | `469.0 – 8,234.0 ms` | `2.73 / 2.39 s` | `1.0668 / 0.5104` | **1.96x** | `0.549 / 0.514` |
| **Chhattisgarhi (`hne`, MMS-1B)** | `167` | `40` (`23.95%`)* | **318.3 ms** | **203.0 ms** | `1,101.5 ms` | `15.0 – 1,922.0 ms` | `1.83 / 1.20 s` | **0.2138 / 0.0736** | **13.60x** | `1.000 / 1.000` |
| **English (`en`, Whisper)** | `145` | `144` (`99.31%`) | `1,454.8 ms` | `1,204.0 ms` | `2,246.8 ms` | `406.0 – 6,844.0 ms` | `1.82 / 1.20 s` | `1.0889 / 0.9892` | **1.01x** | `0.113 / 0.037` |
| **Overall (`ALL`)** | **580** | `452` (`77.93%`) | `1,257.8 ms` | `1,046.5 ms` | `2,609.8 ms` | `15.0 – 8,234.0 ms` | `2.24 / 1.20 s` | `0.8267 / 0.4946` | **2.02x** | `0.570 / 0.667` |

*\*Note on `hne` non-empty rate (`40/167`):* WebSocket streaming calls to `hne` include short silent/noise-only partial frames (`1.0–1.2s` chunks) before user speech onset, where MMS CTC emits an empty string in `~15–203 ms`.

### 2.2 Requested Language vs. Detected Language Routing Matrix (`n = 580`)

| Requested → Detected | `en` | `hi` | `hne` | Notes |
| --- | ---: | ---: | ---: | --- |
| **`auto`** (`126`) | `20` | `106` | `0` | Whisper auto-ID routes Devanagari/Indic speech to `hi` |
| **`en`** (`134`) | `125` (`93.3%`) | `9` (`6.7%`) | `0` | Devanagari / Indian-accented hits mapped to `hi` by Devanagari regex override |
| **`hi`** (`153`) | `0` | `153` (`100.0%`) | `0` | Exact match |
| **`hne`** (`167`) | `0` | `0` | `167` (`100.0%`) | Direct Meta MMS `hne` adapter path |

### 2.3 Input Sample Rates & Client-VAD Bypass Impact (Whisper `hi` + `en`, `n = 413`)

- **Input Sample Rate Distribution (`n = 580`):** `16,000 Hz`: `422` (`72.8%`), `48,000 Hz`: `98` (`16.9%`), `44,100 Hz`: `52` (`9.0%`), `22,050 Hz`: `8` (`1.4%`).
- **Skipping Redundant Server-Side Silero VAD (`vad_filter_used=False`):**

| Whisper VAD Mode | Samples | Inference Mean (ms) | Inference P50 (ms) | Inference P95 (ms) | RTF Mean / P50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Default (`vad_filter_used=None`, Silero ON)** | `390` | `1,668.4 ms` | `1,328.0 ms` | `2,946.2 ms` | `1.1162 / 0.9767` |
| **Client-Trimmed (`vad_filter_used=False`, Silero OFF)** | `23` | **1,116.9 ms** (**-33.1%**) | **875.0 ms** (**-34.1%**) | **1,748.4 ms** | **0.3679 / 0.3054** (**3.2x RTF**) |

---

## 3. STT Performance Across Automated Benchmarks & Live API Logs

| Benchmark / Telemetry Source | Language / Subset | Count | STT Pass Rate | Lang Correct | STT Latency Mean | P50 (Median) | P95 | Min – Max |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **200Q E2E Benchmark** | Chhattisgarhi (`MMS`) | 67 | `66/67` (`98.5%`)* | `67/67` (`100.0%`) | `556.0 ms` | **71.4 ms** | `1,150.5 ms` | `25.7 – 10,027.4 ms` |
| **200Q E2E Benchmark** | Hindi (`Whisper`) | 67 | `67/67` (`100.0%`) | `60/67` (`89.55%`)** | `2,133.2 ms` | `2,322.3 ms` | `2,637.0 ms` | `533.9 – 2,799.3 ms` |
| **200Q E2E Benchmark** | English (`Whisper`) | 66 | `66/66` (`100.0%`) | `66/66` (`100.0%`) | `1,575.7 ms` | `1,388.7 ms` | `2,196.6 ms` | `920.4 – 2,271.4 ms` |
| **200Q E2E Benchmark** | **Overall** | **200** | **199/200 (`99.5%`)** | **193/200 (`96.5%`)** | `1,420.9 ms` | `1,305.0 ms` | `2,557.4 ms` | `25.7 – 10,027.4 ms` |
| **25Q Pilot Benchmark** | All (`8` CG, `8` HI, `9` EN) | 25 | `24/25` (`96.0%`)*** | — | — | — | — | 1 timeout on `CG-01` (`15,013.6 ms`) |
| **27Q Conversational Benchmark** | Chhattisgarhi | 9 | `9/9` (`100.0%`) | `9/9` (`100.0%`) | `367.0 ms` | `382.8 ms` | `490.2 ms` | `219.9 – 541.2 ms` |
| **27Q Conversational Benchmark** | Hindi | 9 | `9/9` (`100.0%`) | `9/9` (`100.0%`) | `2,114.9 ms` | `2,096.6 ms` | `2,254.3 ms` | `1,984.4 – 2,315.7 ms` |
| **27Q Conversational Benchmark** | English | 9 | `9/9` (`100.0%`) | `9/9` (`100.0%`) | `1,969.9 ms` | `1,984.1 ms` | `2,024.9 ms` | `1,839.2 – 2,030.2 ms` |
| **27Q Conversational Benchmark** | **Overall** | **27** | **27/27 (`100.0%`)** | **27/27 (`100.0%`)** | `1,483.9 ms` | `1,984.1 ms` | `2,156.7 ms` | `219.9 – 2,315.7 ms` |
| **18-Turn Multi-Turn Benchmark** | All (`6` CG, `6` HI, `6` EN) | 18 | `18/18` (`100.0%`) | — | `1,309.4 ms` | `695.6 ms` | `3,240.0 ms` | `108.5 – 3,590.7 ms` |
| **Live `/api/voice/turn` Audio** | `audio_wav` turns | 24 | `24/24` (`100.0%`) | — | `1,180.8 ms` | **962.9 ms** | `1,892.9 ms` | `815.4 – 3,814.7 ms` |

*\*Note 1 (`200Q`):* One Chhattisgarhi clip recorded a `10,027.4 ms` cold MMS load spike (`stt_status != PASS` / timeout flag), while the remaining 66 clips ran at a median **`71.4 ms`**.  
*\*\*Note 2 (`200Q` Language Misdetections):* All 7 misdetections were Hindi queries classified as `chhattisgarhi` (`HI-14`, `HI-30`, `HI-44`, `HI-47`, `HI-48`, `HI-52`, `HI-64`) by the downstream Devanagari dialect detector—both use the Devanagari VITS TTS engine and shared RAG flow so end-to-end answers remained accurate (`66/67` HI pass).  
*\*\*\*Note 3 (`25Q` Pilot):* `CG-01` failed STT due to a `15,013.6 ms` HTTP connection pool timeout during early service startup; `24/25` succeeded cleanly.

---

## 4. Phone Bridge STT Quality Guardrails (`logs/phone_calls/`)

Across **34 live Bluetooth Phone Link calls** (`119` user turns), two STT safety mechanisms operated in production:
- **Low-Confidence Noise Drop (`stt_dropped_low_conf`):** **`6` utterances** were intercepted and dropped before reaching the LLM due to near-zero ASR confidence on background noise / garbled narrowband packets (e.g., `"KITनE, Professor E?"` at confidence `0.0118`).
- **Explicit Spoken Language Switch (`language_switch`):** **`1` pure switch** detected (`"Hindi"` in call `edf9da4b`), updating sticky session language cleanly.
