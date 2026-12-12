"""
Phase 0 probe: prove that call audio can flow  caller -> laptop  and  laptop -> caller.

Run these from the uajy-academic-rag-chatbot folder while a Phone Link call is active.

  # 1) Hear the caller: record what Phone Link plays (caller's voice) for 15 s
  python -m phone_bridge.tools.cable_probe record --device "CABLE Output" --seconds 15
  #    one-cable mode: capture Phone Link's speaker via WASAPI loopback instead
  python -m phone_bridge.tools.cable_probe record --loopback "SA272U" --seconds 15

  # 2) Talk to the caller: play a Hindi test sentence into Phone Link's microphone
  python -m phone_bridge.tools.cable_probe play --device "CABLE-A Input"
  python -m phone_bridge.tools.cable_probe play --device "CABLE Input" --text "नमस्ते, यह परीक्षण है।"
  python -m phone_bridge.tools.cable_probe play --device "CABLE-A Input" --wav some_file.wav

  # 3) Both at once (closest to the real bridge): greet the caller, then record their reply
  python -m phone_bridge.tools.cable_probe duplex --in-device "CABLE Output" --out-device "CABLE-A Input"
  python -m phone_bridge.tools.cable_probe duplex --loopback "SA272U" --out-device "CABLE Input"

Recordings are saved in logs/phone_probe/ with a level / bandwidth report.
`play` uses the local TTS server (http://127.0.0.1:8000) when it is running, otherwise a chime.
"""
from __future__ import annotations

import argparse
import io
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

try:
    import sounddevice as sd
    import soundfile as sf
except ImportError:  # pragma: no cover
    sys.exit("Missing packages. Run:  pip install -r phone_bridge/requirements.txt")

from phone_bridge.audio_devices import (
    analyse_recording,
    find_device,
    level_bar,
    resample_linear,
    to_mono,
)

DEFAULT_TEXT = "नमस्ते! यह आई आई आई टी नया रायपुर का ए आई सहायक है। यह एक ऑडियो परीक्षण है।"
TTS_URL = "http://127.0.0.1:8000/synthesize"
OUT_DIR = Path(__file__).resolve().parents[2] / "logs" / "phone_probe"


# ──────────────────────────────────────────────────────────────────────────────
# Test audio
# ──────────────────────────────────────────────────────────────────────────────
def _chime(rate: int = 22050) -> np.ndarray:
    """Three rising tones (C5-E5-G5) so you can recognise the probe on the phone."""
    parts = []
    for freq in (523.25, 659.25, 783.99):
        t = np.arange(int(0.35 * rate)) / rate
        tone = 0.4 * np.sin(2 * np.pi * freq * t) * np.hanning(t.size)
        parts.extend([tone, np.zeros(int(0.08 * rate))])
    return np.concatenate(parts).astype(np.float32)


def load_test_audio(wav: str | None, text: str | None, voice: str) -> tuple[np.ndarray, int, str]:
    """Return (mono float32 audio, sample rate, description)."""
    if wav:
        audio, rate = sf.read(wav, dtype="float32", always_2d=True)
        return to_mono(audio), rate, f"file {wav}"
    try:
        import requests

        resp = requests.post(TTS_URL, json={"text": text or DEFAULT_TEXT, "voice": voice}, timeout=30)
        resp.raise_for_status()
        audio, rate = sf.read(io.BytesIO(resp.content), dtype="float32", always_2d=True)
        return to_mono(audio) * 0.9, rate, f"TTS ({voice}): {text or DEFAULT_TEXT}"
    except Exception as exc:  # noqa: BLE001 - fall back to a chime when TTS is down
        print(f"[i] TTS server unavailable ({exc.__class__.__name__}); playing a chime instead.")
        return _chime(), 22050, "chime"


# ──────────────────────────────────────────────────────────────────────────────
# Playback
# ──────────────────────────────────────────────────────────────────────────────
def play(device_name: str, audio: np.ndarray, rate: int) -> None:
    dev = find_device(device_name, "output")
    data = resample_linear(audio, rate, dev.samplerate)
    data = np.repeat(data[:, None], dev.channels, axis=1)
    print(f"[>] Playing {data.shape[0] / dev.samplerate:.1f}s into '{dev.name}' @ {dev.samplerate} Hz")
    sd.play(data, samplerate=dev.samplerate, device=dev.index, blocking=True)
    print("[>] Playback finished")


# ──────────────────────────────────────────────────────────────────────────────
# Recording
# ──────────────────────────────────────────────────────────────────────────────
def _print_meter(block: np.ndarray, state: dict) -> None:
    now = time.monotonic()
    if now - state.get("last", 0.0) >= 0.1:
        rms = float(np.sqrt(np.mean(block**2))) if block.size else 0.0
        print(f"\r    level {level_bar(rms)}", end="", flush=True)
        state["last"] = now


def record_device(device_name: str, seconds: float) -> tuple[np.ndarray, int, str]:
    dev = find_device(device_name, "input")
    print(f"[o] Recording {seconds:.0f}s from '{dev.name}' @ {dev.samplerate} Hz  (speak on the phone now)")
    chunks: list[np.ndarray] = []
    meter: dict = {}

    def callback(indata, _frames, _time, status):  # noqa: ANN001 - PortAudio signature
        if status:
            print(f"\n[!] {status}")
        mono = to_mono(indata.copy())
        chunks.append(mono)
        _print_meter(mono, meter)

    with sd.InputStream(
        device=dev.index, channels=dev.channels, samplerate=dev.samplerate, dtype="float32", callback=callback
    ):
        time.sleep(seconds)
    print()
    audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    return audio, dev.samplerate, dev.name


def record_loopback(device_name: str, seconds: float) -> tuple[np.ndarray, int, str]:
    """Capture what a playback device is playing (WASAPI loopback) - the one-cable mode."""
    try:
        import pyaudiowpatch as pyaudio  # type: ignore
    except ImportError:
        sys.exit("Loopback mode needs PyAudioWPatch:  pip install PyAudioWPatch")

    pa = pyaudio.PyAudio()
    try:
        needle = device_name.lower()
        names = []
        target = None
        for dev in pa.get_loopback_device_info_generator():
            names.append(dev["name"])
            if needle in dev["name"].lower():
                target = dev
                break
        if target is None:
            raise LookupError(f"No loopback device matching '{device_name}'. Available:\n  - " + "\n  - ".join(names))

        rate = int(target["defaultSampleRate"])
        channels = int(target["maxInputChannels"])
        block = int(rate * 0.02)
        print(f"[o] Loopback-recording {seconds:.0f}s from '{target['name']}' @ {rate} Hz")
        chunks: list[np.ndarray] = []
        meter: dict = {}

        def callback(in_data, _frame_count, _time_info, _status):  # noqa: ANN001
            frame = np.frombuffer(in_data, dtype=np.float32).reshape(-1, channels)
            mono = to_mono(frame).copy()
            chunks.append(mono)
            _print_meter(mono, meter)
            return (None, pyaudio.paContinue)

        stream = pa.open(
            format=pyaudio.paFloat32,
            channels=channels,
            rate=rate,
            frames_per_buffer=block,
            input=True,
            input_device_index=target["index"],
            stream_callback=callback,
        )
        stream.start_stream()
        try:
            time.sleep(seconds)
        finally:
            stream.stop_stream()
            stream.close()
        print()
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return audio, rate, target["name"]
    finally:
        pa.terminate()


def save_and_report(audio: np.ndarray, rate: int, source: str, tag: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_{tag}.wav"
    sf.write(path, audio, rate, subtype="PCM_16")
    report = analyse_recording(audio, rate)
    print("-" * 70)
    print(f"Saved      : {path}")
    print(f"Source     : {source}")
    for key, value in report.items():
        print(f"{key:<11}: {value}")
    if report.get("active_pct", 0) < 2:
        print("VERDICT    : [X] Silence. Phone Link is NOT playing into this device - fix routing (see PHASE0_TEST.md).")
    else:
        print("VERDICT    : [OK] Caller audio reaches the laptop.")
    print("-" * 70)
    return path


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    rec = sub.add_parser("record", help="record the caller's voice")
    src = rec.add_mutually_exclusive_group(required=True)
    src.add_argument("--device", help="recording device substring, e.g. 'CABLE Output'")
    src.add_argument("--loopback", help="playback device substring to loopback-capture, e.g. 'SA272U'")
    rec.add_argument("--seconds", type=float, default=15)

    ply = sub.add_parser("play", help="play test audio to the caller")
    ply.add_argument("--device", required=True, help="playback device substring, e.g. 'CABLE-A Input'")
    ply.add_argument("--wav")
    ply.add_argument("--text")
    ply.add_argument("--voice", default="Female")

    dup = sub.add_parser("duplex", help="greet the caller, then record the reply")
    dsrc = dup.add_mutually_exclusive_group(required=True)
    dsrc.add_argument("--in-device", help="recording device substring, e.g. 'CABLE Output'")
    dsrc.add_argument("--loopback", help="playback device substring to loopback-capture")
    dup.add_argument("--out-device", required=True, help="playback device substring, e.g. 'CABLE-A Input'")
    dup.add_argument("--seconds", type=float, default=15, help="total recording time")
    dup.add_argument("--text", default="नमस्ते! यह ऑडियो परीक्षण है। कृपया बीप के बाद कुछ बोलिए।")
    dup.add_argument("--voice", default="Female")

    args = parser.parse_args()
    try:
        if args.cmd == "record":
            if args.device:
                audio, rate, name = record_device(args.device, args.seconds)
            else:
                audio, rate, name = record_loopback(args.loopback, args.seconds)
            save_and_report(audio, rate, name, "caller")

        elif args.cmd == "play":
            audio, rate, desc = load_test_audio(args.wav, args.text, args.voice)
            print(f"[i] Test audio: {desc}")
            play(args.device, audio, rate)
            print("[?] Did the CALLER hear it on their phone? If yes, laptop -> caller works.")

        elif args.cmd == "duplex":
            greeting, rate, desc = load_test_audio(None, args.text, args.voice)
            print(f"[i] Greeting: {desc}")
            result: dict = {}

            def recorder() -> None:
                if args.in_device:
                    result["rec"] = record_device(args.in_device, args.seconds)
                else:
                    result["rec"] = record_loopback(args.loopback, args.seconds)

            worker = threading.Thread(target=recorder, daemon=True)
            worker.start()
            time.sleep(0.3)
            play(args.out_device, np.concatenate([greeting, _chime(rate)]), rate)
            worker.join()
            audio, rec_rate, name = result["rec"]
            save_and_report(audio, rec_rate, name, "duplex")
            print("[i] The recording should contain the caller's reply but NOT the greeting.")
            print("    If you hear the greeting in it, Phone Link's mic and speaker share one cable (echo).")
    except LookupError as exc:
        print(f"[X] {exc}")
        print("    Run:  python -m phone_bridge.tools.list_devices")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
