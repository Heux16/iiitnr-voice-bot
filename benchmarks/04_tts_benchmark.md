# 04 — Text-to-Speech (TTS) Benchmark

Latency, Real-Time Factor (RTF), synthesis throughput, and streaming time-to-first-audio evaluation of the **Hybrid GPU TTS Microservice** (`TTS/tts_server.py` on Port `8000`), routing Devanagari languages (**Chhattisgarhi & Hindi**) to **Coqui VITS GPU** and **English** to native **Windows SAPI**.

---

## 1. Hybrid TTS Engine Architecture & Model Specifications

**Sources:** [`TTS/tts_server.py`](../TTS/tts_server.py), [`TTS/streaming_tts.py`](../TTS/streaming_tts.py), [`TTS/STREAMING_TTS_GUIDE.md`](../TTS/STREAMING_TTS_GUIDE.md), [`TTS/chattisgarhi-tts-models/Female/config.json`](../TTS/chattisgarhi-tts-models/Female/config.json), [`TTS/chattisgarhi-tts-models/Male/config.json`](../TTS/chattisgarhi-tts-models/Male/config.json)

| Engine Route | Languages Served | Architecture / Checkpoint | Speaking Pace | Audio Format | Checkpoint Size |
| --- | --- | --- | --- | --- | --- |
| **Coqui VITS GPU (`Female`)** | Chhattisgarhi & Hindi (Devanagari) | VITS (`best_model.pth`, 80 mels, `hop_length=256`, `fft_size=1024`) | `length_scale = 0.80` (**1.25x** speed) | `22,050 Hz`, 16-bit mono PCM WAV | `951.65 MB` (`997,882,550 B`) |
| **Coqui VITS GPU (`Male`)** | Chhattisgarhi & Hindi (Devanagari) | VITS (`best_model.pth`, 80 mels, `hop_length=256`, `fft_size=1024`) | `length_scale = 0.80` (**1.25x** speed) | `22,050 Hz`, 16-bit mono PCM WAV | `951.64 MB` (`997,863,990 B`) |
| **Windows SAPI (`Zira` / `David`)** | English (non-Devanagari) | `SAPI.SpVoice` → `SpMemoryStream` (`SAFT22kHz16BitMono`) | `Rate = 0` (**1.00x** speed) | `22,050 Hz`, 16-bit mono PCM WAV | Built-in OS voice |

- **Text Preprocessing (`clean_text_for_tts`):** Automatically strips `📄 Source: Page N` citations, removes Markdown formatting/bullets, and expands currency (`₹`, `Rs.`), percentages (`%`), and digits into spoken Hindi/Devanagari words before VITS inference.
- **Packet-History WebSocket Buffering:** `/stream_sentence` enqueues sentences in `<1 ms` onto an async CUDA worker while `/ws_audio/{session_id}` replays `packet_history` so zero chunks are dropped even if synthesis finishes before browser WebSocket attachment.

---

## 2. 200-Question Trilingual Benchmark TTS Metrics (First 3 Sentences per Response)

**Source:** [`benchmark_200_results.json`](../benchmark_200_results.json) (all `200` queries synthesized; `119` responses had non-zero `tts_dur_sec` logged for exact RTF calculation).

| Language (Engine) | Total | Synthesis Success | TTS Latency Mean | P50 (Median) | P95 | Min – Max | Mean Audio Dur (All / P50) | Mean / P50 RTF (`n=119`) | Real-Time Speedup | Mean WAV Size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Chhattisgarhi (`Coqui VITS`)** | 67 | **67/67 (100%)** | `670.4 ms` | `581.4 ms` | `1,287.4 ms` | `243.0 – 2,396.5 ms` | `7.07 / 7.33 s` | `0.0463 / 0.0449` | **21.6x** | `406.1 KB` |
| **Hindi (`Coqui VITS`)** | 67 | **67/67 (100%)** | `628.2 ms` | `602.5 ms` | `860.3 ms` | `343.5 – 1,260.4 ms` | `9.36 / 8.78 s` | `0.0499 / 0.0454` | **20.0x** | `537.5 KB` |
| **English (`Windows SAPI`)** | 66 | **66/66 (100%)** | **110.3 ms** | **103.2 ms** | `184.4 ms` | `35.2 – 275.7 ms` | `9.91 / 8.29 s` | `0.0060 / 0.0058` | **166.9x** | `569.0 KB` |
| **Overall (`ALL`)** | **200** | **200/200 (100%)** | **471.4 ms** | **499.0 ms** | `916.0 ms` | `35.2 – 2,396.5 ms` | `8.77 / 8.21 s` | `0.0358 / 0.0386` | **27.9x** | `503.9 KB` |

- **Total Generated Speech Audio (`200` clips):** `1,754.84 seconds` (`29.25 minutes`, `100,772.5 KB` ≈ `98.4 MB`) generated in **`94.29 seconds` total synthesis time**.
- **Documented Single-Sentence GPU Peak (`TTS/STREAMING_TTS_GUIDE.md`):** Standalone VITS sentence synthesis benchmarks on NVIDIA RTX 4050 measured **`0.14s – 0.33s` per sentence** (**7.0x – 27.3x** real-time).

---

## 3. TTS Performance Across All Other Benchmarks & Live Logs

| Benchmark / Log Source | Language / Scope | Count | Success Rate | TTS Latency Mean | P50 (Median) | P95 | Min – Max |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **25Q Pilot Benchmark** | Chhattisgarhi (`VITS`) | 8 | `8/8` (`100%`) | `956.5 ms` | `960.9 ms` | `1,503.7 ms` | `556.3 – 1,712.5 ms` |
| **25Q Pilot Benchmark** | Hindi (`VITS`) | 8 | `8/8` (`100%`) | `785.6 ms` | `722.6 ms` | `1,452.9 ms` | `360.4 – 1,731.8 ms` |
| **25Q Pilot Benchmark** | English (`SAPI`) | 9 | `9/9` (`100%`) | **29.7 ms** | **28.3 ms** | `52.4 ms` | `10.4 – 58.7 ms` |
| **25Q Pilot Benchmark** | **Overall** | **25** | **25/25 (`100%`)** | `568.1 ms` | `531.9 ms` | `1,593.2 ms` | `10.4 – 1,731.8 ms` |
| **27Q Conversational Benchmark** | Chhattisgarhi (`VITS`) | 9 | `9/9` (`100%`) | `741.5 ms` | `696.0 ms` | `1,049.7 ms` | `499.9 – 1,151.7 ms` |
| **27Q Conversational Benchmark** | Hindi (`VITS`) | 9 | `9/9` (`100%`) | `729.4 ms` | `758.0 ms` | `922.0 ms` | `475.7 – 957.8 ms` |
| **27Q Conversational Benchmark** | English (`SAPI`) | 9 | `9/9` (`100%`) | **119.4 ms** | `138.4 ms` | `176.3 ms` | `42.0 – 181.0 ms` |
| **27Q Conversational Benchmark** | **Overall** | **27** | **27/27 (`100%`)** | `530.1 ms` | `619.5 ms` | `939.5 ms` | `42.0 – 1,151.7 ms` |
| **18-Turn Multi-Turn Benchmark** | Chhattisgarhi (`VITS`) | 6 | `6/6` (`100%`) | `824.1 ms` | `832.5 ms` | `1,080.9 ms` | `420.9 – 1,120.2 ms` |
| **18-Turn Multi-Turn Benchmark** | Hindi (`VITS`) | 6 | `6/6` (`100%`) | `840.5 ms` | `916.8 ms` | `1,209.9 ms` | `272.6 – 1,279.0 ms` |
| **18-Turn Multi-Turn Benchmark** | English (`SAPI`) | 6 | `6/6` (`100%`) | **105.7 ms** | `93.0 ms` | `185.6 ms` | `37.4 – 192.8 ms` |
| **18-Turn Multi-Turn Benchmark** | **Overall** | **18** | **18/18 (`100%`)** | `590.1 ms` | `715.2 ms` | `1,144.0 ms` | `37.4 – 1,279.0 ms` |
| **Live `/api/voice/turn` Calls** | Successful TTS Turns | 38 | `38/38` | `697.7 ms` | `553.5 ms` | `1,928.7 ms` | `68.5 – 2,616.5 ms` |

---

## 4. Live Streaming First-Chunk Latency (`first_audio_ms - first_sentence_ms`)

In the live Bluetooth Phone Bridge (`logs/phone_calls/*.jsonl`, **99 completed turns** across **34 calls**), sentences stream to TTS immediately as LLM tokens hit sentence boundaries. The incremental time added by TTS synthesis + audio queuing to start playing Sentence 1 (`first_audio_ms - first_sentence_ms`) is consistently sub-second across every language:

| Language | Completed Turns | First-Sentence Mean / P50 (ms) | First-Audio (TTFA) Mean / P50 (ms) | **TTS First-Chunk Delta Mean** | **Delta P50** | **Delta P95** | Delta Min – Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Hindi** | 55 | `2,456.1 / 1,943.4 ms` | `2,786.4 / 2,214.1 ms` | **330.3 ms** | `314.2 ms` | `664.9 ms` | `5.7 – 793.5 ms` |
| **Chhattisgarhi** | 30 | `1,412.2 / 1,511.2 ms` | `1,700.1 / 1,906.4 ms` | **287.9 ms** | `356.0 ms` | `576.0 ms` | `5.9 – 662.8 ms` |
| **English** | 14 | `1,331.9 / 981.6 ms` | `1,658.6 / 1,407.6 ms` | **326.7 ms** | `343.5 ms` | `694.8 ms` | `5.3 – 1,000.0 ms` |
| **Overall (`ALL`)** | **99** | `1,980.8 / 1,610.2 ms` | `2,297.7 / 2,060.5 ms` | **317.0 ms** | **326.0 ms** | **662.1 ms** | `5.3 – 1,000.0 ms` |

> **Key Takeaway:** Streaming sentence-by-sentence keeps the **TTS overhead to time-to-first-audio at just `317.0 ms` mean (`326.0 ms` median)** regardless of total response length, even when full spoken answers run `12–29` seconds end-to-end.
