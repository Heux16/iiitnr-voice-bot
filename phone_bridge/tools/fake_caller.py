"""
fake_caller.py — Test the full Phone Bridge (STT -> RAG -> TTS) WITHOUT a real phone call.

Feeds a WAV file (e.g. a recorded question or the Phase 0 `20261212_010024_duplex.wav`) directly
into `CallController` at real-time speed, records the agent's spoken WAV responses to
`logs/phone_probe/fake_caller_reply.wav`, and prints the full transcript + latencies.

Usage (with STT :8001 and TTS :8000 running):
    python -m phone_bridge.tools.fake_caller --wav logs/phone_probe/20261212_010024_duplex.wav
    python -m phone_bridge.tools.fake_caller --ask "बीटेक सीएसई की फीस कितनी है?"
"""
from __future__ import annotations

import argparse
import asyncio
import io
import logging
from pathlib import Path

import numpy as np
import soundfile as sf

from app.voice_pipeline import VoicePipeline
from phone_bridge.audio_devices import to_mono
from phone_bridge.audio_in import FrameResampler
from phone_bridge.audio_out import decode_and_resample_wav
from phone_bridge.call_controller import CallController
from phone_bridge.config import BridgeConfig
from phone_bridge.tts_client import TtsClient

OUT_WAV = Path(__file__).resolve().parents[2] / "logs" / "phone_probe" / "fake_caller_reply.wav"


class _FakeCapture:
    def __init__(self) -> None:
        self.queue: asyncio.Queue[bytes] = asyncio.Queue()

    def drain(self) -> None:
        while not self.queue.empty():
            self.queue.get_nowait()

    def start_recording(self, _path: Path) -> None:
        pass

    def stop_recording(self) -> None:
        pass


class _FakePlayer:
    def __init__(self, rate: int = 22050) -> None:
        self.rate = rate
        self.clips: list[np.ndarray] = []
        self._playing = False
        self._started_ts = 0.0
        self._drained = asyncio.Event()
        self._drained.set()

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def ms_since_started(self) -> float:
        return 1000.0

    @property
    def ms_since_stopped(self) -> float:
        return 1000.0

    def enqueue_wav(self, wav_bytes: bytes) -> float:
        pcm = decode_and_resample_wav(wav_bytes, self.rate, 1, gain=1.0)[:, 0]
        self.clips.append(pcm)
        self._drained.set()
        return pcm.size / self.rate

    def stop_now(self) -> None:
        self._playing = False
        self._drained.set()

    async def wait_until_drained(self, timeout: float | None = None) -> bool:
        return True


async def _run(args: argparse.Namespace) -> int:
    cfg = BridgeConfig(record_calls_wav=False, reprompt_silence_s=60.0)
    pipeline = VoicePipeline()
    pipeline.warm_up()
    tts = TtsClient(cfg.tts_url, voice=cfg.tts_voice)

    if args.wav:
        audio, sr = sf.read(args.wav, dtype="float32", always_2d=True)
        mono = to_mono(audio)
    else:
        wav_bytes = await tts.synthesize(args.ask)
        if not wav_bytes:
            print("[X] Could not synthesize --ask question via TTS")
            return 1
        audio, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
        mono = to_mono(audio)

    # Append 2.5 seconds of trailing silence so STT's EOU/silence detector finalizes cleanly.
    mono = np.concatenate([mono, np.zeros(int(sr * 2.5), dtype=np.float32)])
    resampler = FrameResampler(sr, cfg.stt_sample_rate, cfg.stt_frame_samples)
    frames = resampler.push(mono)

    capture = _FakeCapture()
    player = _FakePlayer()
    stop_event = asyncio.Event()
    controller = CallController(cfg, pipeline, capture, player, tts)

    async def _feeder() -> None:
        await asyncio.sleep(0.5)  # let greeting enqueue
        print(f"[fake_caller] Streaming {len(frames)} frames ({len(frames) * 0.032:.1f}s) to STT...")
        for frame in frames:
            await capture.queue.put(frame)
            await asyncio.sleep(0.032)
        await asyncio.sleep(args.wait)
        stop_event.set()

    feeder_task = asyncio.create_task(_feeder())
    try:
        await controller.run_call("fake01", stop_event, caller_label="fake_caller")
    finally:
        feeder_task.cancel()
        tts.close()

    if player.clips:
        OUT_WAV.parent.mkdir(parents=True, exist_ok=True)
        full = np.concatenate(player.clips)
        sf.write(OUT_WAV, full, player.rate, subtype="PCM_16")
        print(f"[OK] Saved {len(player.clips)} agent clips ({full.size / player.rate:.1f}s) to {OUT_WAV}")
    else:
        print("[!] No agent audio clips were produced.")
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-5s | %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--wav", help="caller question WAV file")
    src.add_argument("--ask", help="text to synthesize as the fake caller's question")
    parser.add_argument("--wait", type=float, default=8.0, help="seconds to wait for RAG+TTS reply after audio ends")
    return asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
