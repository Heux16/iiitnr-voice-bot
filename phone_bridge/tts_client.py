"""
tts_client.py — Async HTTP client for the local GPU TTS service (:8000/synthesize).

Pre-synthesizes fixed conversational phrases (greeting, filler, reprompt, goodbye, error)
at bridge startup so they play with 0 ms latency, and synthesizes dynamic RAG sentences
on demand without blocking the asyncio event loop.
"""
from __future__ import annotations

import asyncio
import logging

import requests

LOGGER = logging.getLogger(__name__)


class TtsClient:
    """Async wrapper around the local GPU TTS `/synthesize` endpoint."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        *,
        voice: str = "Female",
        timeout_s: float = 25.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._voice = voice
        self._timeout_s = timeout_s
        self._session = requests.Session()
        # Keep GPU synthesis serialised cleanly so sentences finish in order without OOM/contention.
        self._gpu_lock = asyncio.Lock()
        self._phrase_cache: dict[str, bytes] = {}

    def health_check(self, timeout: float = 4.0) -> dict:
        resp = self._session.get(f"{self._base_url}/health", timeout=timeout)
        resp.raise_for_status()
        return resp.json()

    def _synthesize_sync(self, text: str, voice: str) -> bytes:
        resp = self._session.post(
            f"{self._base_url}/synthesize",
            json={"text": text, "voice": voice},
            timeout=self._timeout_s,
        )
        resp.raise_for_status()
        return resp.content

    async def synthesize(self, text: str, *, voice: str | None = None) -> bytes | None:
        cleaned = (text or "").strip()
        if not cleaned:
            return None
        chosen_voice = voice or self._voice
        cache_key = f"{chosen_voice}::{cleaned}"
        if cache_key in self._phrase_cache:
            return self._phrase_cache[cache_key]

        async with self._gpu_lock:
            try:
                return await asyncio.to_thread(self._synthesize_sync, cleaned, chosen_voice)
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("TTS synthesis failed for %r: %s", cleaned[:60], exc)
                return None

    async def warm_phrases(self, phrases: dict[str, str]) -> dict[str, bytes]:
        """Pre-synthesize fixed call phrases (greeting, filler, etc.) into memory."""
        cached: dict[str, bytes] = {}
        for key, text in phrases.items():
            wav = await self.synthesize(text)
            if wav:
                self._phrase_cache[f"{self._voice}::{text.strip()}"] = wav
                cached[key] = wav
                LOGGER.info("Pre-cached TTS phrase '%s' (%d bytes)", key, len(wav))
            else:
                LOGGER.warning("Failed to pre-cache TTS phrase '%s'", key)
        return cached

    def close(self) -> None:
        self._session.close()
