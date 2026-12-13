# 09 — Live Voice API & Bluetooth Phone Bridge Telemetry

Empirical runtime telemetry from real production/test sessions across two live voice entrypoints:
1. **Voice REST API (`/api/voice/turn`)** logged in `logs/call_logs.jsonl` (`44` turns from `2026-11-10` to `2026-12-10`).
2. **Bluetooth Phone Link Two-Way Call Bridge** logged in `logs/phone_calls/*.jsonl` (`34` complete call sessions, `119` user turns across Hindi, Chhattisgarhi, and English, running on the local `BAAI/bge-m3` index).

---

## 1. `/api/voice/turn` Call Log Telemetry (`n = 44`)

**Source:** [`logs/call_logs.jsonl`](../logs/call_logs.jsonl) (`2026-11-10T23:01:40` to `2026-12-10T23:49:24`)

- **Input Mix:** `24` `audio_wav` turns (`54.5%`), `20` `text` turns (`45.5%`).
- **Outcome Status:** `42` `completed` (`95.5%`), `2` `failed` (`4.5%`).

| Stage | Sample Count (`n`) | Mean Latency | Median (P50) | P95 | Min – Max |
| --- | ---: | ---: | ---: | ---: | --- |
| **STT (`audio_wav` only)** | `24` | `1,180.8 ms` | `962.9 ms` | `1,892.9 ms` | `815.4 – 3,814.7 ms` |
| **Retrieval** | `40` | `854.7 ms` | `969.5 ms` | `1,459.5 ms` | `4.2 – 3,097.6 ms` |
| **LLM Generation** | `42` | `9,312.0 ms` | `5,114.8 ms` | `19,315.6 ms` | `1,280.8 – 82,669.2 ms` |
| **TTS Synthesis** | `38` | `697.7 ms` | `553.5 ms` | `1,928.7 ms` | `68.5 – 2,616.5 ms` |
| **Total Turn Latency** | **44** | `10,320.3 ms` | `6,642.6 ms` | `19,583.5 ms` | `1,885.6 – 82,675.4 ms` |

---

## 2. Live Bluetooth Phone Link Bridge Telemetry (`34` Calls / `119` Turns)

**Source:** `34` JSONL session logs in [`logs/phone_calls/`](../logs/phone_calls/) (`2026-12-12` to `2026-12-14`, running the full streaming voice bridge with `BAAI/bge-m3` local retrieval, streaming LLM, filler audio, and barge-in cancellation).

### 2.1 Session & Event Summary

| Telemetry Metric | Measured Value |
| --- | --- |
| **Total Call Sessions Logged** | `34` sessions |
| **Call Duration (`duration_s`)** | Mean `85.59 s` \| P50 `54.64 s` \| P95 `217.89 s` \| Min–Max `7.33 – 306.00 s` \| Total `2,910.01 s` (`48.5 min`) |
| **Turns per Call** | Mean `3.50` \| P50 `2.50` \| P95 `9.10` \| Min–Max `0 – 14` |
| **Total User Turns (`turn` events)** | `119` (`99` completed, `20` cancelled via caller barge-in = **`16.8%` barge-in rate**) |
| **Language Mix (Completed Turns, `n=99`)** | Hindi: `55` (`55.6%`), Chhattisgarhi: `30` (`30.3%`), English: `14` (`14.1%`) |
| **Filler Playback Usage** | `97 / 99` completed turns (`98.0%`: `55/55` HI, `30/30` CG, `12/14` EN) |
| **STT Low-Confidence Noise Drops** | `6` dropped turns (`stt_dropped_low_conf`) |
| **Explicit Language Switch Events** | `1` (`language_switch` to `hindi` on `"Hindi"`) |
| **Operator Escalation Tickets** | `2` (`escalation_ticket`, both `reason="repeated_refusal"` in Chhattisgarhi) |
| **Refusals Among Completed Turns** | `23 / 99` (`23.2%`: `7` HI, `10` CG, `6` EN) |

### 2.2 Per-Stage Live Streaming Latencies by Language (`99` Completed Turns)

| Metric | Hindi (`n=55`) | Chhattisgarhi (`n=30`) | English (`n=14`) | Overall (`n=99`) |
| --- | --- | --- | --- | --- |
| **`retrieve_ms` (Mean / P50 / P95)** | `1,172.5 / 816.0 / 3,828.2`<br>(`1.3 – 5,890.8`) | **`517.0 / 183.6 / 1,225.4`**<br>(`125.9 – 1,640.3`) | `801.5 / 643.0 / 2,238.0`<br>(`98.1 – 3,648.8`) | **`921.4 / 595.4 / 3,521.1`**<br>(`1.3 – 5,890.8`) |
| **`first_token_ms` (Mean / P50 / P95)** | `2,708.2 / 2,165.9 / 6,277.2`<br>(`n=48`, `1.3 – 6,901.1`) | `1,834.8 / 1,799.3 / 2,424.0`<br>(`n=20`, `1,252.6 – 3,119.0`) | `1,503.8 / 1,635.7 / 2,821.0`<br>(`n=8`, `156.7 – 3,262.5`) | **`2,351.6 / 2,000.8 / 5,661.7`**<br>(`n=76`, `1.3 – 6,901.1`) |
| **`first_sentence_ms` (Mean / P50 / P95)** | `2,456.1 / 1,943.4 / 6,233.8`<br>(`1.3 – 6,965.0`) | `1,412.2 / 1,511.2 / 2,552.3`<br>(`269.7 – 3,171.9`) | `1,331.9 / 981.6 / 3,449.4`<br>(`156.7 – 3,648.8`) | **`1,980.8 / 1,610.2 / 5,549.5`**<br>(`1.3 – 6,965.0`) |
| **`first_audio_ms` / TTFA (Mean / P50 / P95)** | `2,786.4 / 2,214.1 / 6,771.6`<br>(`34.0 – 7,389.1`) | **`1,700.1 / 1,906.4 / 3,060.1`**<br>(`286.4 – 3,649.9`) | **`1,658.6 / 1,407.6 / 3,700.2`**<br>(`174.6 – 3,785.8`) | **`2,297.7 / 2,060.5 / 5,874.1`**<br>(`34.0 – 7,389.1`) |
| **TTS First-Chunk Delta (`audio - sent`)** | `330.3 / 314.2 / 664.9`<br>(`5.7 – 793.5`) | `287.9 / 356.0 / 576.0`<br>(`5.9 – 662.8`) | `326.7 / 343.5 / 694.8`<br>(`5.3 – 1,000.0`) | **`317.0 / 326.0 / 662.1`**<br>(`5.3 – 1,000.0`) |
| **`total_ms` Full Playback (Mean / P50 / P95)** | `14,486.7 / 13,275.4 / 22,532.7`<br>(`6,073.8 – 29,562.9`) | `15,208.0 / 13,603.2 / 22,795.8`<br>(`8,363.7 – 25,422.4`) | **`4,105.5 / 3,988.2 / 6,340.9`**<br>(`2,435.3 – 6,915.6`) | `13,237.3 / 12,673.0 / 22,337.9`<br>(`2,435.3 – 29,562.9`) |

*Note:* `first_token_ms` is recorded on turns that streamed LLM tokens (`n=76`), whereas the `23` retrieval-refusal turns emitted canned localized refusals directly to TTS (`first_sentence_ms` without LLM token streaming), making `first_sentence_ms` mean slightly lower than `first_token_ms` mean.

### 2.3 Fast-Path Cache Hits vs. Full RAG Turns in Live Calls

| Execution Path | Turns | First Audio (TTFA) Mean / P50 / Min–Max | Total Playback Mean / P50 / Min–Max |
| --- | ---: | ---: | ---: |
| **Semantic FAQ Fast-Path (`retrieve_ms < 50 ms`)** | `1` | **34.0 ms** (`34.0 ms`) | `7,365.7 ms` (`7,365.7 ms`) |
| **Full Hybrid RAG (`retrieve_ms >= 50 ms`)** | `98` | `2,320.8 / 2,078.5 ms` (`153.5 – 7,389.1`) | `13,297.2 / 12,718.9 ms` (`2,435.3 – 29,562.9`) |

### 2.4 Key Live Telemetry Findings

1. **Time-to-First-Audio (TTFA) vs. Total Turn Time:** Streaming sentences directly into TTS enables the caller to hear the start of the answer in **`2.06 seconds` median (`1.41s` English, `1.91s` Chhattisgarhi, `2.21s` Hindi)** even though full multi-sentence spoken answers take `12.7 seconds` median to finish playing.
2. **Local `BAAI/bge-m3` Retrieval Wins:** Median live retrieval dropped to **`595.4 ms`** overall (and **`183.6 ms`** median on Chhattisgarhi queries), down dramatically from `3.17s–4.59s` under legacy cloud embeddings + LLM rewrite.
3. **Barge-In Responsiveness:** `20` of `119` caller turns (`16.8%`) cleanly cancelled in-flight responses when the caller spoke mid-reply (`barge-in`).
4. **Residual Telephony Challenges:** Narrowband Bluetooth HFP audio occasionally produces garbled ASR hypotheses (`6` low-confidence drops, `2` Chhattisgarhi repeated-refusal escalation tickets when noisy transcripts were rejected by the RAG gate).
