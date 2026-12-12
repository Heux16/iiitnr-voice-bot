"""
audio_in.py — Live caller audio capture + streaming 16 kHz PCM16 frame producer.

Supports both verified Phase 0 modes:
  * Loopback mode (Mode B, 1 free VB-CABLE): captures Phone Link's playback device
    (e.g. "Speakers" or "SA272U") via WASAPI loopback (`PyAudioWPatch`).
  * Direct input mode (Mode A, 2 VB-CABLEs): captures a WASAPI recording device
    (e.g. "CABLE Output") via `sounddevice.InputStream`.

Outputs fixed-size 512-sample (32 ms, 1024-byte) 16 kHz mono 16-bit PCM frames that match
`STT/stt-service` Silero VAD's exact frame size.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
import wave
from pathlib import Path

import numpy as np

from phone_bridge.audio_devices import find_device, resample_linear, to_mono

LOGGER = logging.getLogger(__name__)

try:
    import soxr  # type: ignore
except ImportError:  # pragma: no cover
    soxr = None


class FrameResampler:
    """
    Stateful streaming resampler: arbitrary-length float32 mono blocks at `src_rate`
    -> exact `frame_samples` (default 512) int16 PCM byte frames at `dst_rate` (default 16000).
    """

    def __init__(
        self,
        src_rate: int,
        dst_rate: int = 16000,
        frame_samples: int = 512,
        gain: float = 1.0,
    ) -> None:
        self.src_rate = int(src_rate)
        self.dst_rate = int(dst_rate)
        self.frame_samples = int(frame_samples)
        self.gain = float(gain)
        self._stream = (
            soxr.ResampleStream(self.src_rate, self.dst_rate, num_channels=1, dtype="float32")
            if (soxr is not None and self.src_rate != self.dst_rate)
            else None
        )
        self._buf = np.zeros(0, dtype=np.float32)

    def push(self, mono_float32: np.ndarray) -> list[bytes]:
        if mono_float32.size == 0:
            return []
        block = np.asarray(mono_float32, dtype=np.float32)
        if self.src_rate == self.dst_rate:
            resampled = block
        elif self._stream is not None:
            resampled = self._stream.resample_chunk(block, last=False)
        else:
            resampled = resample_linear(block, self.src_rate, self.dst_rate)

        if resampled.size == 0:
            return []
        if self.gain != 1.0:
            resampled = resampled * self.gain

        self._buf = np.concatenate((self._buf, resampled)) if self._buf.size else resampled
        frames: list[bytes] = []
        n_full = self._buf.size // self.frame_samples
        if n_full > 0:
            take = n_full * self.frame_samples
            pcm = np.clip(self._buf[:take], -1.0, 1.0)
            pcm16 = (pcm * 32767.0).astype("<i2")
            for i in range(n_full):
                start = i * self.frame_samples
                frames.append(pcm16[start : start + self.frame_samples].tobytes())
            self._buf = self._buf[take:]
        return frames

    def reset(self) -> None:
        self._buf = np.zeros(0, dtype=np.float32)
        if soxr is not None and self.src_rate != self.dst_rate:
            self._stream = soxr.ResampleStream(
                self.src_rate, self.dst_rate, num_channels=1, dtype="float32"
            )


class AudioCapture:
    """
    Captures live audio from Windows WASAPI (loopback or normal input) and feeds
    16 kHz PCM16 32 ms frames into an asyncio.Queue.
    """

    def __init__(
        self,
        device_substring: str,
        *,
        use_loopback: bool = True,
        dst_rate: int = 16000,
        frame_samples: int = 512,
        gain: float = 1.0,
        queue_maxsize: int = 250,
    ) -> None:
        self._device_substring = device_substring
        self._use_loopback = use_loopback
        self._dst_rate = dst_rate
        self._frame_samples = frame_samples
        self._gain = gain
        self._queue_maxsize = queue_maxsize

        self._loop: asyncio.AbstractEventLoop | None = None
        self._queue: asyncio.Queue[bytes] | None = None
        self._resampler: FrameResampler | None = None
        self._running = False
        self._device_name = ""
        self._src_rate = 0
        self._last_frame_ts = 0.0
        self._heartbeat_task: asyncio.Task | None = None

        # Backend handles
        self._sd_stream = None
        self._pa = None
        self._pa_stream = None

        # Optional per-call WAV recording (16 kHz mono PCM16, exactly what STT receives)
        self._wav_lock = threading.Lock()
        self._wav_writer: wave.Wave_write | None = None

    @property
    def device_name(self) -> str:
        return self._device_name

    @property
    def src_rate(self) -> int:
        return self._src_rate

    @property
    def queue(self) -> asyncio.Queue[bytes]:
        if self._queue is None:
            raise RuntimeError("AudioCapture has not been started")
        return self._queue

    def start_recording(self, path: Path) -> None:
        """Start saving the 16 kHz PCM16 caller stream to a WAV file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = wave.open(str(path), "wb")
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(self._dst_rate)
        with self._wav_lock:
            old = self._wav_writer
            self._wav_writer = writer
        if old is not None:
            try:
                old.close()
            except Exception:
                pass

    def stop_recording(self) -> None:
        with self._wav_lock:
            writer = self._wav_writer
            self._wav_writer = None
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass

    def _enqueue_frame(self, frame: bytes) -> None:
        self._last_frame_ts = time.monotonic()
        with self._wav_lock:
            if self._wav_writer is not None:
                try:
                    self._wav_writer.writeframes(frame)
                except Exception:
                    pass
        if self._loop is None or self._queue is None or not self._running:
            return

        def _put() -> None:
            assert self._queue is not None
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                self._queue.put_nowait(frame)
            except asyncio.QueueFull:
                pass

        self._loop.call_soon_threadsafe(_put)

    def _on_mono_block(self, mono: np.ndarray) -> None:
        if not self._running or self._resampler is None:
            return
        for frame in self._resampler.push(mono):
            self._enqueue_frame(frame)

    def drain(self) -> None:
        """Discard any buffered audio frames (e.g. when starting a new call)."""
        if self._queue is None:
            return
        while True:
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    async def _silence_heartbeat(self) -> None:
        """
        WASAPI loopback only fires callbacks while the target playback device has an active
        render stream. If Phone Link momentarily pauses rendering right after the caller stops
        speaking, emit zero frames so STT's silence / EOU timer still advances cleanly.
        """
        zero_frame = b"\x00" * (self._frame_samples * 2)
        interval_s = self._frame_samples / self._dst_rate  # 0.032 s
        while self._running:
            await asyncio.sleep(interval_s)
            if time.monotonic() - self._last_frame_ts >= interval_s * 3:
                self._enqueue_frame(zero_frame)

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        if self._running:
            return
        self._loop = loop
        self._queue = asyncio.Queue(maxsize=self._queue_maxsize)
        self._running = True
        self._last_frame_ts = time.monotonic()

        if self._use_loopback:
            self._start_loopback()
        else:
            self._start_sounddevice()

        self._heartbeat_task = loop.create_task(self._silence_heartbeat())
        LOGGER.info(
            "AudioCapture started: '%s' (%d Hz -> %d Hz, loopback=%s)",
            self._device_name,
            self._src_rate,
            self._dst_rate,
            self._use_loopback,
        )

    def _start_sounddevice(self) -> None:
        import sounddevice as sd

        dev = find_device(self._device_substring, "input")
        self._device_name = dev.name
        self._src_rate = dev.samplerate
        self._resampler = FrameResampler(
            dev.samplerate, self._dst_rate, self._frame_samples, self._gain
        )

        def callback(indata, _frames, _time_info, status):  # noqa: ANN001
            if status:
                LOGGER.debug("AudioCapture input status: %s", status)
            self._on_mono_block(to_mono(indata.copy()))

        self._sd_stream = sd.InputStream(
            device=dev.index,
            channels=dev.channels,
            samplerate=dev.samplerate,
            dtype="float32",
            blocksize=int(dev.samplerate * 0.02),
            callback=callback,
        )
        self._sd_stream.start()

    def _start_loopback(self) -> None:
        import pyaudiowpatch as pyaudio  # type: ignore

        pa = pyaudio.PyAudio()
        needle = self._device_substring.lower()
        names = []
        target = None
        for dev in pa.get_loopback_device_info_generator():
            names.append(dev["name"])
            if needle in dev["name"].lower():
                target = dev
                break
        if target is None:
            pa.terminate()
            raise LookupError(
                f"No WASAPI loopback device matching '{self._device_substring}'. Available:\n  - "
                + "\n  - ".join(names)
            )

        rate = int(target["defaultSampleRate"])
        channels = int(target["maxInputChannels"])
        block = int(rate * 0.02)
        self._pa = pa
        self._device_name = target["name"]
        self._src_rate = rate
        self._resampler = FrameResampler(rate, self._dst_rate, self._frame_samples, self._gain)

        def callback(in_data, _frame_count, _time_info, _status):  # noqa: ANN001
            frame = np.frombuffer(in_data, dtype=np.float32).reshape(-1, channels)
            self._on_mono_block(to_mono(frame).copy())
            return (None, pyaudio.paContinue)

        self._pa_stream = pa.open(
            format=pyaudio.paFloat32,
            channels=channels,
            rate=rate,
            frames_per_buffer=block,
            input=True,
            input_device_index=target["index"],
            stream_callback=callback,
        )
        self._pa_stream.start_stream()

    def stop(self) -> None:
        self._running = False
        self.stop_recording()
        if self._heartbeat_task is not None:
            self._heartbeat_task.cancel()
            self._heartbeat_task = None
        if self._sd_stream is not None:
            try:
                self._sd_stream.stop()
                self._sd_stream.close()
            except Exception:
                pass
            self._sd_stream = None
        if self._pa_stream is not None:
            try:
                self._pa_stream.stop_stream()
                self._pa_stream.close()
            except Exception:
                pass
            self._pa_stream = None
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None
        LOGGER.info("AudioCapture stopped")
