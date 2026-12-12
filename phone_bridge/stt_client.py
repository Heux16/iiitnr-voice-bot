"""
stt_client.py — Async WebSocket client for the local GPU STT service (:8001/ws/stt/{id}).

Streams 16 kHz mono PCM16 frames from `AudioCapture` to the STT server and yields typed
`SttEvent` objects (`speech_started`, `partial`, `final`, `error`, `session_ended`).
"""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import AsyncIterator

import websockets

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class SttEvent:
    type: str
    session_id: str
    text: str = ""
    confidence: float | None = None
    utterance_id: int | None = None
    interrupt_previous_response: bool = False
    error_message: str | None = None
    eou_prob: float | None = None
    detected_language: str | None = None

    @classmethod
    def from_json(cls, raw: str) -> "SttEvent":
        data = json.loads(raw)
        return cls(
            type=str(data.get("type", "")),
            session_id=str(data.get("session_id", "")),
            text=str(data.get("text", "")),
            confidence=data.get("confidence"),
            utterance_id=data.get("utterance_id"),
            interrupt_previous_response=bool(data.get("interrupt_previous_response", False)),
            error_message=data.get("error_message"),
            eou_prob=data.get("eou_prob"),
            detected_language=data.get("detected_language"),
        )


class SttStreamClient:
    """Manages one WebSocket session per phone call against `STT/stt-service`."""

    def __init__(self, base_ws_url: str, session_id: str, *, api_key: str = "") -> None:
        url = f"{base_ws_url.rstrip('/')}/{session_id}"
        if api_key:
            url += f"?api_key={api_key}"
        self._url = url
        self._session_id = session_id
        self._ws = None
        self._closed = False

    async def connect(self) -> None:
        self._ws = await websockets.connect(
            self._url,
            max_size=2**20,
            ping_interval=20,
            ping_timeout=20,
        )
        self._closed = False
        LOGGER.info("[%s] Connected to STT WebSocket: %s", self._session_id, self._url)

    async def send_audio(self, pcm16_frame: bytes) -> None:
        if self._ws is None or self._closed:
            return
        try:
            await self._ws.send(pcm16_frame)
        except Exception as exc:  # noqa: BLE001
            LOGGER.debug("[%s] STT send_audio error: %s", self._session_id, exc)
            self._closed = True

    async def set_language(self, stt_lang: str) -> None:
        """Lock this STT WebSocket session to a specific language ('hi', 'en', 'hne', 'auto')."""
        if self._ws is None or self._closed:
            return
        try:
            await self._ws.send(json.dumps({"action": "set_language", "language": stt_lang}))
            LOGGER.info("[%s] Sent STT set_language=%s", self._session_id, stt_lang)
        except Exception as exc:  # noqa: BLE001
            LOGGER.debug("[%s] STT set_language error: %s", self._session_id, exc)

    async def send_stop(self) -> None:
        if self._ws is None or self._closed:
            return
        try:
            await self._ws.send(json.dumps({"action": "stop"}))
        except Exception:
            pass

    async def events(self) -> AsyncIterator[SttEvent]:
        if self._ws is None:
            return
        try:
            async for message in self._ws:
                if not isinstance(message, str):
                    continue
                try:
                    yield SttEvent.from_json(message)
                except Exception as exc:  # noqa: BLE001
                    LOGGER.warning("[%s] Ignoring malformed STT message: %s", self._session_id, exc)
        except websockets.ConnectionClosed:
            LOGGER.info("[%s] STT WebSocket closed", self._session_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("[%s] STT WebSocket receive error: %s", self._session_id, exc)
        finally:
            self._closed = True

    async def close(self) -> None:
        self._closed = True
        if self._ws is not None:
            try:
                await self.send_stop()
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
