"""
audio_out.py — Interruptible sentence-by-sentence audio player for the phone call.

Keeps a persistent WASAPI OutputStream open on the virtual cable playback endpoint
(e.g. "CABLE Input (VB-Audio Virtual Cable)"). Sentences from the TTS service are decoded,
resampled to the cable's native sample rate (typically 48 kHz), and pushed into a lock-protected
FIFO deque played back gaplessly by the PortAudio callback.

Calling `stop_now()` clears the deque immediately so barge-in silences the agent within ~20 ms.
"""
from __future__ import annotations

import asyncio
import io
import logging
import threading
import time
from collections import deque

import numpy as np
import sounddevice as sd
import soundfile as sf

from phone_bridge.audio_devices import Device, find_device, resample_linear, to_mono

LOGGER = logging.getLogger(__name__)

try:
    import soxr  # type: ignore
except ImportError:  # pragma: no cover
    soxr = None


def decode_and_resample_wav(
    wav_bytes: bytes,
    dst_rate: int,
    dst_channels: int,
    gain: float = 0.9,
) -> np.ndarray:
    """Decode WAV bytes and return (frames, dst_channels) float32 at dst_rate."""
    audio, src_rate = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
    mono = to_mono(audio)
    if src_rate != dst_rate and mono.size > 0:
        if soxr is not None:
            mono = soxr.resample(mono, src_rate, dst_rate).astype(np.float32, copy=False)
        else:
            mono = resample_linear(mono, src_rate, dst_rate)
    if gain != 1.0:
        mono = np.clip(mono * gain, -1.0, 1.0)
    return np.repeat(mono[:, None], dst_channels, axis=1)


class AudioPlayer:
    """Gapless, interruptible playback queue to a WASAPI output device."""

    def __init__(self, device_substring: str, *, gain: float = 0.9) -> None:
        self._device_substring = device_substring
        self._gain = float(gain)
        self._dev: Device | None = None
        self._stream: sd.OutputStream | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

        self._lock = threading.Lock()
        self._queue: deque[np.ndarray] = deque()
        self._current: np.ndarray | None = None
        self._offset: int = 0
        self._playing: bool = False
        self._last_started_ts: float = 0.0
        self._last_stopped_ts: float = 0.0
        self._drained_event: asyncio.Event | None = None

    @property
    def device_name(self) -> str:
        return self._dev.name if self._dev else ""

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._playing or self._current is not None or bool(self._queue)

    @property
    def ms_since_started(self) -> float:
        if self._last_started_ts <= 0:
            return 1e9
        return (time.monotonic() - self._last_started_ts) * 1000.0

    @property
    def ms_since_stopped(self) -> float:
        if self._last_stopped_ts <= 0:
            return 1e9
        return (time.monotonic() - self._last_stopped_ts) * 1000.0

    def _signal_drained(self) -> None:
        if self._loop is not None and self._drained_event is not None:
            self._loop.call_soon_threadsafe(self._drained_event.set)

    def _callback(self, outdata, frames: int, _time_info, status) -> None:  # noqa: ANN001
        if status:
            LOGGER.debug("AudioPlayer output status: %s", status)
        written = 0
        became_idle = False

        with self._lock:
            while written < frames:
                if self._current is None:
                    if not self._queue:
                        break
                    self._current = self._queue.popleft()
                    self._offset = 0
                remaining = self._current.shape[0] - self._offset
                take = min(remaining, frames - written)
                outdata[written : written + take] = self._current[self._offset : self._offset + take]
                self._offset += take
                written += take
                if self._offset >= self._current.shape[0]:
                    self._current = None
                    self._offset = 0

            if written < frames:
                outdata[written:] = 0.0
                if self._playing and self._current is None and not self._queue:
                    self._playing = False
                    self._last_stopped_ts = time.monotonic()
                    became_idle = True

        if became_idle:
            self._signal_drained()

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        if self._stream is not None:
            return
        self._loop = loop
        self._drained_event = asyncio.Event()
        self._drained_event.set()
        self._dev = find_device(self._device_substring, "output")
        self._stream = sd.OutputStream(
            device=self._dev.index,
            channels=self._dev.channels,
            samplerate=self._dev.samplerate,
            dtype="float32",
            blocksize=int(self._dev.samplerate * 0.02),
            callback=self._callback,
        )
        self._stream.start()
        LOGGER.info(
            "AudioPlayer started: '%s' (%d Hz, %d ch)",
            self._dev.name,
            self._dev.samplerate,
            self._dev.channels,
        )

    def enqueue_wav(self, wav_bytes: bytes) -> float:
        """Decode and enqueue a WAV clip. Returns its duration in seconds."""
        if self._dev is None:
            raise RuntimeError("AudioPlayer has not been started")
        pcm = decode_and_resample_wav(wav_bytes, self._dev.samplerate, self._dev.channels, self._gain)
        if pcm.shape[0] == 0:
            return 0.0
        with self._lock:
            was_idle = not self._playing and self._current is None and not self._queue
            self._queue.append(pcm)
            self._playing = True
            if was_idle:
                self._last_started_ts = time.monotonic()
            if self._loop is not None and self._drained_event is not None:
                self._loop.call_soon_threadsafe(self._drained_event.clear)
        return pcm.shape[0] / self._dev.samplerate

    def stop_now(self) -> None:
        """Immediately silence playback and discard all queued sentences (barge-in)."""
        with self._lock:
            self._queue.clear()
            self._current = None
            self._offset = 0
            if self._playing:
                self._playing = False
                self._last_stopped_ts = time.monotonic()
        self._signal_drained()

    async def wait_until_drained(self, timeout: float | None = None) -> bool:
        """Wait until every enqueued clip has finished playing. Returns True if drained."""
        if self._drained_event is None or not self.is_playing:
            return True
        try:
            await asyncio.wait_for(self._drained_event.wait(), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            return False

    def stop(self) -> None:
        self.stop_now()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        LOGGER.info("AudioPlayer stopped")
