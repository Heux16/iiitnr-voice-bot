"""
Shared audio-device helpers for the phone bridge and its Phase 0 tools.

Device naming on Windows with VB-Audio installed (note the counter-intuitive naming):
  * "CABLE Input  (VB-Audio Virtual Cable)"  -> a PLAYBACK device  (you write audio INTO the cable)
  * "CABLE Output (VB-Audio Virtual Cable)"  -> a RECORDING device (you read audio OUT of the cable)
Whatever is played into "CABLE Input" comes out of "CABLE Output".

All lookups are restricted to the WASAPI host API: it gives the lowest latency in shared
mode and exposes each endpoint exactly once (MME truncates names to 31 characters).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import sounddevice as sd


@dataclass(frozen=True)
class Device:
    index: int
    name: str
    samplerate: int
    channels: int  # channels we will open (mono content is up/down-mixed as needed)


def _wasapi_index() -> int:
    for i, api in enumerate(sd.query_hostapis()):
        if "WASAPI" in api["name"]:
            return i
    raise RuntimeError("WASAPI host API not available in this PortAudio build")


def find_device(name_substring: str, kind: str) -> Device:
    """
    Find a WASAPI device whose name contains ``name_substring`` (case-insensitive).

    kind: "input" (recording device) or "output" (playback device).
    Raises LookupError listing the candidates when nothing matches.
    """
    if kind not in ("input", "output"):
        raise ValueError("kind must be 'input' or 'output'")
    wasapi = _wasapi_index()
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    needle = name_substring.lower()
    candidates = []
    for idx, dev in enumerate(sd.query_devices()):
        if dev["hostapi"] != wasapi or dev[key] <= 0:
            continue
        candidates.append(dev["name"])
        if needle in dev["name"].lower():
            return Device(
                index=idx,
                name=dev["name"],
                samplerate=int(dev["default_samplerate"]),
                channels=min(2, int(dev[key])),
            )
    raise LookupError(
        f"No WASAPI {kind} device matching '{name_substring}'. Available {kind}s:\n  - "
        + "\n  - ".join(candidates)
    )


def to_mono(block: np.ndarray) -> np.ndarray:
    """(frames, channels) float32 -> (frames,) float32."""
    if block.ndim == 1:
        return block
    return block.mean(axis=1, dtype=np.float32)


def resample_linear(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """
    Simple linear-interpolation resampler for mono float32 audio.

    Good enough for probes and for upsampling TTS to a device rate. The real-time capture path
    uses a polyphase filter (soxr / scipy) to avoid aliasing when downsampling 48k -> 16k.
    """
    if src_rate == dst_rate or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    duration = audio.size / src_rate
    n_out = max(1, int(round(duration * dst_rate)))
    x_old = np.linspace(0.0, duration, num=audio.size, endpoint=False)
    x_new = np.linspace(0.0, duration, num=n_out, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def dbfs(value: float) -> float:
    return 20.0 * math.log10(max(value, 1e-9))


def level_bar(rms: float, width: int = 40) -> str:
    """Render an RMS level as a text meter from -60 dBFS (empty) to 0 dBFS (full)."""
    db = dbfs(rms)
    filled = int(round(width * min(1.0, max(0.0, (db + 60.0) / 60.0))))
    return "#" * filled + "-" * (width - filled) + f" {db:6.1f} dBFS"


def analyse_recording(audio: np.ndarray, rate: int) -> dict:
    """
    Summarise a mono recording: level stats, how much of it contains signal, and an estimate
    of the *content* bandwidth.

    Bluetooth call audio comes in two flavours:
      * narrowband (CVSD codec, 8 kHz sampling)  -> almost no energy above ~3.8 kHz
      * wideband   (mSBC codec, 16 kHz sampling) -> real speech energy up to ~7 kHz
    The STT models were tuned on 16 kHz audio, so knowing which one Phone Link delivers tells
    us how much accuracy tuning Phase 4 will need.
    """
    result: dict = {
        "duration_s": round(audio.size / rate, 2),
        "peak_dbfs": round(dbfs(float(np.max(np.abs(audio))) if audio.size else 0.0), 1),
        "rms_dbfs": round(dbfs(float(np.sqrt(np.mean(audio**2))) if audio.size else 0.0), 1),
    }
    frame = int(0.032 * rate)
    if audio.size < frame * 4:
        result.update(active_pct=0.0, bandwidth="unknown (too short)")
        return result

    n_frames = audio.size // frame
    frames = audio[: n_frames * frame].reshape(n_frames, frame)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1))
    active = frame_rms > 10 ** (-45 / 20)  # louder than -45 dBFS counts as signal
    result["active_pct"] = round(100.0 * float(active.mean()), 1)
    if active.sum() < 5:
        result["bandwidth"] = "unknown (no signal - check routing)"
        return result

    window = np.hanning(frame)
    spectrum = np.zeros(frame // 2 + 1)
    for f in frames[active]:
        spectrum += np.abs(np.fft.rfft(f * window)) ** 2
    freqs = np.fft.rfftfreq(frame, d=1.0 / rate)
    speech = spectrum[(freqs >= 300) & (freqs < 3400)].sum()
    upper = spectrum[(freqs >= 4200) & (freqs < 7000)].sum()
    ratio = float(upper / speech) if speech > 0 else 0.0
    result["hf_energy_ratio"] = round(ratio, 4)
    if rate < 12000:
        result["bandwidth"] = "narrowband (device rate itself is < 12 kHz)"
    elif ratio < 0.003:
        result["bandwidth"] = "NARROWBAND (~8 kHz call audio, CVSD) - expect lower STT accuracy"
    else:
        result["bandwidth"] = "WIDEBAND (~16 kHz call audio, mSBC) - good for STT"
    return result
