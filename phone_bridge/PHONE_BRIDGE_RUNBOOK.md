# Phone Bridge Runbook (OnePlus 13R → Phone Link → IIIT-NR AI Agent)

This connects real calls on your **OnePlus 13R +91 SIM** to your local GPU **STT + RAG + TTS** voice agent — with **nothing to buy** and **zero echo**.

---

## Verified Windows Audio Setup (`Win + R` → `mmsys.cpl`)

- **Playback tab:** `Speakers (2- Realtek(R) Audio)` = **Default Device** _(keep speaker volume audible/low — muting Windows mutes loopback capture)_
- **Recording tab:** `CABLE Output (VB-Audio Virtual Cable)` = **Default Device** _(Phone Link mic)_
- **Turn off Bluetooth earbuds** (`OnePlus Buds 3`, `GS510`, `realme Buds`) before starting.
- Keep **Phone Link** open on the laptop and connected to your OnePlus 13R.

---

## Start Order (3 terminals)

### Terminal 1 — GPU TTS Service (Port 8000, `minor1` env)

```powershell
cd "D:\iiit nr\sem 5\New folder (2)\uajy-academic-rag-chatbot\TTS"
& "C:\Users\ASUS\anaconda3\envs\minor1\python.exe" tts_server.py
```

### Terminal 2 — GPU STT Service (Port 8001, `minor1` env)

```powershell
cd "D:\iiit nr\sem 5\New folder (2)\uajy-academic-rag-chatbot\STT\stt-service"
$env:STT_EOS_SILENCE_MS="800"; $env:STT_EOU_MIN_SILENCE_MS="450"
& "C:\Users\ASUS\anaconda3\envs\minor1\python.exe" run.py
```

### Terminal 3 — Phone Bridge (`uajy-rag` env)

```powershell
cd "D:\iiit nr\sem 5\New folder (2)\uajy-academic-rag-chatbot"
& "C:\Users\ASUS\anaconda3\envs\uajy-rag\python.exe" -m phone_bridge.run_bridge
```

Once you see **`[READY] Listening for calls on Windows Phone Link...`**, dial your OnePlus 13R from any phone!

---

## Useful Flags

| Flag                                       | When to use                                                                                       |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------- |
| `--no-auto-accept`                         | If you (or MacroDroid / OnePlus built-in setting) accept the call instead of laptop UI Automation |
| `--manual`                                 | Press Enter to start/end a call session manually (useful for quick testing)                       |
| `--once`                                   | Handle one call and exit                                                                          |
| `--in-device "SA272U"`                     | If you moved Phone Link output to your monitor in Windows Volume Mixer                            |
| `--in-device "CABLE Output" --no-loopback` | If you ever switch to 2-cable mode (VB-CABLE + VB-CABLE A+B)                                      |
| `--no-wav`                                 | Skip saving per-call caller WAV recordings                                                        |

---

## Testing Without a Real Call

```powershell
cd "D:\iiit nr\sem 5\New folder (2)\uajy-academic-rag-chatbot"
# Test RAG + sentence streaming alone (no STT/TTS needed):
& "C:\Users\ASUS\anaconda3\envs\uajy-rag\python.exe" -m app.voice_pipeline "BTech CSE ki fees kitni hai"

# Test full STT -> RAG -> TTS loop using a recorded phone WAV (needs STT + TTS running):
& "C:\Users\ASUS\anaconda3\envs\uajy-rag\python.exe" -m phone_bridge.tools.fake_caller --wav logs\phone_probe\20261212_010024_duplex.wav
```

---

## Logs & Latency Debugging

Every call saves two files in `logs\phone_calls\`:

- `<timestamp>_<call_id>.jsonl` — per-turn transcript, response, language, `retrieve_ms`, `first_token_ms`, `first_sentence_ms`, `first_audio_ms`, `total_ms`.
- `<timestamp>_<call_id>_caller.wav` — exact 16 kHz mono PCM16 audio fed to STT (useful for tuning Whisper/MMS on narrowband phone audio).

## Troubleshooting

- **Caller hears nothing:** check `mmsys.cpl` → Recording tab → **`CABLE Output`** is **Default Device** (or set Phone Link Input = `CABLE Output` in _Settings → System → Sound → Volume mixer_).
- **Agent doesn't hear caller:** check `mmsys.cpl` → Playback tab → **`Speakers (2- Realtek(R) Audio)`** is **Default Device** and **not muted** (keep volume ≥ 10%).
- **Auto-accept doesn't click the incoming call button:** run `python -m phone_bridge.tools.phonelink_probe dump > logs\phone_probe\ringing_ui.txt` while a call is ringing and check the Accept button name/ID, or run the bridge with `--no-auto-accept` and use MacroDroid / manual Accept.
