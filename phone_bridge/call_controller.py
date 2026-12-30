"""
call_controller.py — Full-duplex async state machine for a single live phone call.

Lifecycle for one call:
  Greeting -> Listening -> Thinking -> Speaking -> Listening ... -> Goodbye / Ended

Key features:
  * Streams 16 kHz PCM16 frames from `AudioCapture` to the GPU STT WebSocket (`:8001`).
  * Plays a pre-cached Hindi greeting immediately upon connect.
  * Interrupts (barge-in) immediately when STT emits `speech_started` during playback.
  * Streams LLM sentences concurrently into GPU TTS (`:8000`) and gapless `AudioPlayer`.
  * Plays a short filler if the first TTS sentence takes longer than `filler_delay_s`.
  * Re-prompts on prolonged silence and enforces `max_call_duration_s` (5 minutes).
  * Writes per-turn latency JSONL logs to `logs/phone_calls/`.
"""
from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import threading
import time
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Callable

from app.helpdesk_store import HelpdeskStore
from app.prompt_builder import detect_query_language, is_chhattisgarhi
from app.voice_pipeline import VoicePipeline, VoiceTurnStats
from phone_bridge.config import BridgeConfig
from phone_bridge.stt_client import SttEvent, SttStreamClient
from phone_bridge.tts_client import TtsClient

LOGGER = logging.getLogger(__name__)

_LANG_TO_STT_CODE = {
    "hindi": "hi",
    "english": "en",
    "chhattisgarhi": "hne",
}

# Short, unambiguous farewell utterances (only matched when the utterance has <= 6 words and no '?').
_GOODBYE_RE = re.compile(
    r"^\s*(?:"
    r"(?:okay|ok|alright|fine|thanks|thank you|thx|bye|goodbye|bye bye|good night|see you)[\s,!.]*"
    r"|(?:ठीक है|अच्छा|शुक्रिया|धन्यवाद|बाय|बाय बाय|नमस्ते|अलविदा|रखता हूँ|रखती हूँ|कॉल रख|हो गया|बस इतना ही)[\s,।!.]*"
    r")+\s*$",
    re.IGNORECASE,
)

# Bare greeting / mic-check utterances that shouldn't trigger RAG or "let me look that up" fillers.
_HELLO_ONLY_RE = re.compile(
    r"^\s*(?:hello+|hi+|hey|हेलो|हैलो|हाय|नमस्ते|नमस्कार|जी|हाँ|हां|प्रणाम|जय जोहार)[\s,!।.]*$",
    re.IGNORECASE,
)

# System announcements injected by Android / Google Dialer (e.g. call recording notice).
_SYSTEM_ANNOUNCEMENT_RE = re.compile(
    r"(this call is now being recorded|call recording has ended|"
    r"यह कॉल रिकॉर्ड की जा रही है|कॉल रिकॉर्डिंग समाप्त)",
    re.IGNORECASE,
)

_DEV_PRE = r"(?:^|[\s,।?!.\"'()\-])"
_DEV_POST = r"(?=$|[\s,।?!.\"'()\-])"

_CG_LANG_TOK = r"(?:छत्तीसगढ़ी|छत्तीसगढी|छतीसगढ़ी|छतीसगढी|छत्तीसगड़ी|छतीसगड़ी|छतिसगढ़ी|छतिसगड़ी)"
_HI_LANG_TOK = r"(?:हिंदी|हिन्दी|हिंदि)"
_EN_LANG_TOK = r"(?:इंग्लिश|इंग्लिस|इंगलिश|अंग्रेजी|अंग्रेज़ी|अंगरेजी)"
_DEV_POSTP = r"(?:में|मे|म|मा|ल|ले)"
_DEV_SWITCH_VERB = (
    r"(?:बताओ|बताइए|बताव|बतावा|बताहू|बोलो|बोलिए|बोलव|बोलहू|"
    r"बात[\s,।]+करो|बात[\s,।]+करिए|बात[\s,।]+करहू|"
    r"जवाब[\s,।]+(?:दो|दें|दीजिए|देहू)|समझाओ|समझाइए|समझाव|बदल[\s,।]+(?:दो|दें|करो))"
)
_EN_SWITCH_VERBS = r"(?:speak|talk|answer|reply|respond|switch|change|explain|tell(?:\s+me)?|continue)"
_ROMAN_SWITCH_TAILS = r"(?:mein|me|mai|ma|please|batao|bolo|baat\s*karo)"

_LANG_SWITCH_EXPLICIT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "chhattisgarhi",
        re.compile(
            rf"{_DEV_PRE}(?P<phrase>{_CG_LANG_TOK}(?:[\s,।]+{_DEV_POSTP}(?:[\s,।]+{_DEV_SWITCH_VERB})?|[\s,।]+{_DEV_SWITCH_VERB})){_DEV_POST}",
            re.IGNORECASE,
        ),
    ),
    (
        "chhattisgarhi",
        re.compile(
            rf"(?P<phrase>(?:\b{_EN_SWITCH_VERBS}\s+(?:to\s+|in\s+)?|\b(?:in|to)\s+)(?:chhattisgarhi|chhatisgarhi|chattisgarhi)\b|\b(?:chhattisgarhi|chhatisgarhi|chattisgarhi)\s+{_ROMAN_SWITCH_TAILS}\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "hindi",
        re.compile(
            rf"{_DEV_PRE}(?P<phrase>{_HI_LANG_TOK}(?:[\s,।]+{_DEV_POSTP}(?:[\s,।]+{_DEV_SWITCH_VERB})?|[\s,।]+{_DEV_SWITCH_VERB})){_DEV_POST}",
            re.IGNORECASE,
        ),
    ),
    (
        "hindi",
        re.compile(
            rf"(?P<phrase>(?:\b{_EN_SWITCH_VERBS}\s+(?:to\s+|in\s+)?|\b(?:in|to)\s+)hindi\b|\bhindi\s+{_ROMAN_SWITCH_TAILS}\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "english",
        re.compile(
            rf"{_DEV_PRE}(?P<phrase>{_EN_LANG_TOK}(?:[\s,।]+{_DEV_POSTP}(?:[\s,।]+{_DEV_SWITCH_VERB})?|[\s,।]+{_DEV_SWITCH_VERB})){_DEV_POST}",
            re.IGNORECASE,
        ),
    ),
    (
        "english",
        re.compile(
            rf"(?P<phrase>(?:\b{_EN_SWITCH_VERBS}\s+(?:to\s+|in\s+)?|\b(?:in|to)\s+)english\b|\benglish\s+{_ROMAN_SWITCH_TAILS}\b)",
            re.IGNORECASE,
        ),
    ),
)

_LANG_SWITCH_BARE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "chhattisgarhi",
        re.compile(
            rf"(?:{_DEV_PRE}(?P<phrase>{_CG_LANG_TOK}){_DEV_POST}|\b(?P<phrase_en>chhattisgarhi|chhatisgarhi|chattisgarhi)\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "hindi",
        re.compile(
            rf"(?:{_DEV_PRE}(?P<phrase>{_HI_LANG_TOK}){_DEV_POST}|\b(?P<phrase_en>hindi)\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "english",
        re.compile(
            rf"(?:{_DEV_PRE}(?P<phrase>{_EN_LANG_TOK}){_DEV_POST}|\b(?P<phrase_en>english)\b)",
            re.IGNORECASE,
        ),
    ),
)

_SWITCH_WRAPPER_WORDS = frozenset({
    "can", "you", "could", "please", "now", "from", "on", "for", "me", "i", "want", "to",
    "ok", "okay", "hi", "hello", "hey",
    "जी", "कृपया", "प्लीज", "अब", "से", "आप", "तुम", "मुझे", "मोला", "हमला", "जरा", "ज़रा",
    "थोड़ा", "कि", "जवाब", "बात", "करो", "करिए", "करहू", "बताओ", "बताइए", "बताव",
    "बोलो", "बोलिए", "भाषा",
})


def detect_language_switch_request(text: str) -> tuple[str | None, bool]:
    """
    Detect an explicit mid-call or Turn-1 language switch request.

    Returns ``(target_language, is_pure_switch)`` where ``target_language`` is one of
    ``'chhattisgarhi'``, ``'hindi'``, ``'english'``, or ``None``.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return None, False

    best_lang: str | None = None
    best_match: re.Match[str] | None = None

    for lang, pat in _LANG_SWITCH_EXPLICIT_PATTERNS:
        for match in pat.finditer(cleaned):
            if best_match is None or match.end() > best_match.end():
                best_lang = lang
                best_match = match

    if best_match is None:
        words = re.findall(r"[\u0900-\u097F]+|[a-zA-Z]+", cleaned)
        if len(words) <= 4:
            for lang, pat in _LANG_SWITCH_BARE_PATTERNS:
                for match in pat.finditer(cleaned):
                    if best_match is None or match.end() > best_match.end():
                        best_lang = lang
                        best_match = match

    if best_lang is None or best_match is None:
        return None, False

    remainder = cleaned[: best_match.start()] + " " + cleaned[best_match.end() :]
    rem_tokens = [
        tok.lower()
        for tok in re.findall(r"[\u0900-\u097F]+|[a-zA-Z0-9]+", remainder)
        if tok.lower() not in _SWITCH_WRAPPER_WORDS
    ]
    return best_lang, len(rem_tokens) < 2


_ESCALATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:talk|speak|connect(?:\s+me)?|transfer(?:\s+me|\s+the\s+call)?|forward|put\s+me\s+through)\s+"
        r"(?:to|with)\s+(?:a\s+|an\s+|the\s+)?(?:(?:academic|admissions?|admin)\s+)?"
        r"(?:human|real\s+person|person|agent|counselor|counsellor|officer|staff|someone|office)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:human\s+(?:agent|support|help|representative)|real\s+person|call\s*back|callback|"
        r"(?:request|log|schedule)\s+(?:a\s+)?(?:call\s*back|callback|human))\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?:अधिकारी|स्टाफ|इंसान|किसी\s+व्यक्ति|काउंसलर|कार्यालय|ऑफिस|एडमिन|साहब)\s*"
        rf"(?:से|को|ले|म|में)\s*(?:बात|गोठ|कनेक्ट|ट्रांसफर|मिला|कॉल|संपर्क)",
        re.IGNORECASE,
    ),
    re.compile(r"(?:कॉल\s*बैक|कॉलबैक|वापस\s*कॉल|कॉल\s*करवा)", re.IGNORECASE),
)


def detect_escalation_request(text: str) -> bool:
    """Return True when the caller explicitly asks for a human counselor or callback."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    return any(pat.search(cleaned) for pat in _ESCALATION_PATTERNS)


def is_goodbye_utterance(text: str) -> bool:
    cleaned = (text or "").strip()
    if not cleaned or "?" in cleaned or "क्या" in cleaned or len(cleaned.split()) > 6:
        return False
    return bool(_GOODBYE_RE.match(cleaned))


def is_hello_only_utterance(text: str) -> bool:
    return bool(_HELLO_ONLY_RE.match((text or "").strip()))


def is_system_announcement(text: str) -> bool:
    return bool(_SYSTEM_ANNOUNCEMENT_RE.search(text or ""))


class CallState(str, Enum):
    GREETING = "greeting"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    GOODBYE = "goodbye"
    ENDED = "ended"


class CallController:
    """Orchestrates one active phone call end-to-end."""

    def __init__(
        self,
        config: BridgeConfig,
        pipeline: VoicePipeline,
        audio_capture,
        audio_player,
        tts_client: TtsClient,
        *,
        stt_factory: Callable[[str], SttStreamClient] | None = None,
        on_request_hangup: Callable[[], None] | None = None,
        helpdesk_store: HelpdeskStore | None = None,
    ) -> None:
        self._cfg = config
        self._pipeline = pipeline
        self._capture = audio_capture
        self._player = audio_player
        self._tts = tts_client
        self._stt_factory = stt_factory or (
            lambda sid: SttStreamClient(
                self._cfg.stt_ws_url, sid, api_key=self._cfg.stt_api_key
            )
        )
        self._on_request_hangup = on_request_hangup
        self._helpdesk_store = helpdesk_store or HelpdeskStore(self._cfg.helpdesk_db_path)

        self.state: CallState = CallState.ENDED
        self._history: list[dict[str, str]] = []
        self._session_lang: str | None = None
        self._locked_language: str | None = None
        self._active_stt: SttStreamClient | None = None
        self._reprompt_count: int = 0
        self._low_conf_streak: int = 0
        self._last_activity_ts: float = 0.0
        self._turn_counter: int = 0
        self._last_filler: str = ""

        self._active_turn_task: asyncio.Task | None = None
        self._active_cancel_event: threading.Event | None = None
        self._log_path: Path | None = None
        self._wav_path: Path | None = None
        self._call_id: str = ""
        self._caller_label: str = ""
        self._call_started_iso: str = ""
        self._consecutive_refusals: int = 0
        self._spoken_escalation_notice: bool = False
        self._topics: list[str] = []
        self._refused_queries: list[str] = []
        self._escalated: bool = False
        self._faq_hits: int = 0
        self._first_audio_samples: list[float] = []

    def _log_record(self, record: dict) -> None:
        if self._log_path is None:
            return
        try:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as exc:  # noqa: BLE001
            LOGGER.debug("Failed writing call log: %s", exc)

    def _cancel_active_turn(self, reason: str) -> None:
        if self._active_cancel_event is not None:
            self._active_cancel_event.set()
        if self._active_turn_task is not None and not self._active_turn_task.done():
            self._active_turn_task.cancel()
        self._player.stop_now()
        LOGGER.info("[%s] Cancelled active turn (%s)", self._call_id, reason)

    async def _speak_fixed(self, text: str, *, allow_barge_in: bool = False) -> None:
        wav = await self._tts.synthesize(text)
        if not wav:
            return
        self._player.enqueue_wav(wav)
        if not allow_barge_in:
            await self._player.wait_until_drained(timeout=30.0)

    def _pick_filler(self, transcript: str, asr_lang_hint: str | None = None) -> str:
        """Choose a natural filler matching the locked or detected query language."""
        lang = self._locked_language or detect_query_language(
            transcript, hint_lang=asr_lang_hint, session_lang=self._session_lang
        )
        if lang == "english" and self._cfg.filler_phrases_english:
            pool = self._cfg.filler_phrases_english
        elif lang == "chhattisgarhi" and self._cfg.filler_phrases_chhattisgarhi:
            pool = self._cfg.filler_phrases_chhattisgarhi
        else:
            pool = self._cfg.filler_phrases_hindi or (self._cfg.filler_text,)

        choices = [p for p in pool if p != self._last_filler] or list(pool)
        chosen = random.choice(choices)
        self._last_filler = chosen
        return chosen

    async def _lock_call_language(self, detected_lang: str, *, force: bool = False) -> None:
        if not force and (not self._cfg.lock_language_after_turn1 or self._locked_language is not None):
            return
        changed = self._locked_language != detected_lang
        self._locked_language = detected_lang
        self._session_lang = detected_lang
        stt_code = _LANG_TO_STT_CODE.get(detected_lang)
        if changed and stt_code and self._active_stt is not None:
            await self._active_stt.set_language(stt_code)
        if changed:
            LOGGER.info(
                "[%s] Locked call language -> reply=%s, stt=%s (force=%s)",
                self._call_id,
                detected_lang,
                stt_code or "auto",
                force,
            )

    async def _unlock_call_language(self, reason: str) -> None:
        prev = self._locked_language
        self._locked_language = None
        if self._active_stt is not None:
            await self._active_stt.set_language("auto")
        LOGGER.info("[%s] Unlocked STT language (was=%s): %s", self._call_id, prev, reason)

    def _escalation_reply_for(self, language: str) -> str:
        return {
            "english": self._cfg.escalation_reply_english,
            "chhattisgarhi": self._cfg.escalation_reply_chhattisgarhi,
        }.get(language, self._cfg.escalation_reply_hindi)

    def _record_escalation_ticket(self, *, language: str, reason: str, query: str) -> int | None:
        try:
            ticket_id = self._helpdesk_store.create_ticket(
                call_id=self._call_id,
                caller_label=self._caller_label,
                language=language,
                reason=reason,
                unresolved_query=query,
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("[%s] Failed creating helpdesk ticket: %s", self._call_id, exc)
            ticket_id = None
        self._escalated = True
        self._log_record(
            {
                "event": "escalation_ticket",
                "call_id": self._call_id,
                "ticket_id": ticket_id,
                "reason": reason,
                "language": language,
                "query": query,
                "ts": datetime.now().isoformat(timespec="seconds"),
            }
        )
        return ticket_id

    async def _run_turn(
        self,
        transcript: str,
        utterance_id: int | None,
        asr_lang_hint: str | None = None,
        stt_confidence: float | None = None,
    ) -> None:
        self._turn_counter += 1
        turn_id = self._turn_counter
        cancel_event = threading.Event()
        self._active_cancel_event = cancel_event
        self.state = CallState.THINKING

        t_turn_start = time.perf_counter()
        first_audio_ms: float | None = None
        filler_played = False
        filler_text_used = ""
        stats = VoiceTurnStats(query=transcript)
        loop = asyncio.get_running_loop()
        sentence_queue: asyncio.Queue[str | None] = asyncio.Queue()

        # Lock STT language immediately on Turn 1 once confidence meets threshold (or MMS hit 'hne'),
        # so subsequent turns skip Whisper auto-detect without locking on garbled low-conf audio.
        effective_hint = self._locked_language or asr_lang_hint
        can_lock = (
            stt_confidence is None
            or stt_confidence >= self._cfg.min_lock_confidence
            or asr_lang_hint == "hne"
        )
        if self._cfg.lock_language_after_turn1 and self._locked_language is None and can_lock:
            inferred = detect_query_language(
                transcript, hint_lang=asr_lang_hint, session_lang=self._session_lang
            )
            await self._lock_call_language(inferred)
            effective_hint = self._locked_language

        def _rag_producer() -> None:
            try:
                for sent in self._pipeline.stream_answer(
                    transcript,
                    self._history,
                    lang_hint=effective_hint,
                    session_lang=self._session_lang,
                    phone_mode=True,
                    cancel_event=cancel_event,
                    stats_out=stats,
                ):
                    if cancel_event.is_set():
                        break
                    loop.call_soon_threadsafe(sentence_queue.put_nowait, sent)
            except Exception as exc:  # noqa: BLE001
                LOGGER.exception("[%s] Turn %d RAG error: %s", self._call_id, turn_id, exc)
                loop.call_soon_threadsafe(sentence_queue.put_nowait, self._cfg.error_text)
            finally:
                loop.call_soon_threadsafe(sentence_queue.put_nowait, None)

        rag_task = asyncio.create_task(asyncio.to_thread(_rag_producer))
        spoke_any = False

        async def _play_filler() -> None:
            nonlocal filler_played, filler_text_used
            if self._cfg.filler_delay_s > 0:
                await asyncio.sleep(self._cfg.filler_delay_s)
            if not cancel_event.is_set() and not spoke_any and self.state == CallState.THINKING:
                phrase = self._pick_filler(transcript, asr_lang_hint=asr_lang_hint)
                wav = await self._tts.synthesize(phrase)
                if wav and not cancel_event.is_set() and not spoke_any:
                    filler_played = True
                    filler_text_used = phrase
                    self.state = CallState.SPEAKING
                    self._player.enqueue_wav(wav)
                    LOGGER.info("[%s] Turn %d played filler: %r", self._call_id, turn_id, phrase)

        filler_task = asyncio.create_task(_play_filler())

        try:
            while True:
                sentence = await sentence_queue.get()
                if sentence is None or cancel_event.is_set():
                    break
                wav = await self._tts.synthesize(sentence)
                if cancel_event.is_set():
                    break
                if wav:
                    if not spoke_any:
                        first_audio_ms = (time.perf_counter() - t_turn_start) * 1000.0
                        spoke_any = True
                        filler_task.cancel()
                    self.state = CallState.SPEAKING
                    self._player.enqueue_wav(wav)

            await rag_task
            if not cancel_event.is_set():
                await self._player.wait_until_drained(timeout=90.0)
                if stats.full_text:
                    self._history.append({"role": "user", "content": transcript})
                    self._history.append({"role": "assistant", "content": stats.full_text})
                    self._history = self._history[-10:]
                    self._session_lang = self._locked_language or stats.detected_language
                self._topics.append(transcript)
                if stats.faq_cache_hit:
                    self._faq_hits += 1
                if first_audio_ms is not None:
                    self._first_audio_samples.append(first_audio_ms)
                if stats.refused:
                    self._consecutive_refusals += 1
                    self._refused_queries.append(transcript)
                    esc_lang = self._locked_language or stats.detected_language
                    turn_ticket_id: int | None = None
                    try:
                        turn_ticket_id, created_new, ask_count = self._helpdesk_store.raise_or_increment_ticket(
                            query=transcript,
                            channel="phone",
                            call_id=self._call_id,
                            caller_label=self._caller_label,
                            language=esc_lang,
                            reason="oos_unanswered_phone",
                            refusal_detail="voice_refusal",
                        )
                        self._escalated = True
                        self._log_record(
                            {
                                "event": "escalation_ticket",
                                "call_id": self._call_id,
                                "ticket_id": turn_ticket_id,
                                "reason": "oos_unanswered_phone",
                                "language": esc_lang,
                                "query": transcript,
                                "created_new": created_new,
                                "ask_count": ask_count,
                                "ts": datetime.now().isoformat(timespec="seconds"),
                            }
                        )
                    except Exception as exc:  # noqa: BLE001
                        LOGGER.warning("[%s] Failed auto-raising ticket: %s", self._call_id, exc)

                    if (
                        self._cfg.auto_escalate_refusal_streak > 0
                        and self._consecutive_refusals >= self._cfg.auto_escalate_refusal_streak
                        and not self._spoken_escalation_notice
                    ):
                        if self._cfg.auto_escalate_refusal_streak > 1:
                            self._record_escalation_ticket(
                                language=esc_lang,
                                reason="repeated_refusal",
                                query="; ".join(self._refused_queries[-self._cfg.auto_escalate_refusal_streak :]),
                            )
                        self._spoken_escalation_notice = True
                        self.state = CallState.SPEAKING
                        await self._speak_fixed(self._escalation_reply_for(esc_lang), allow_barge_in=True)
                        await self._player.wait_until_drained(timeout=15.0)
                else:
                    turn_ticket_id = None
                    self._consecutive_refusals = 0

                try:
                    self._helpdesk_store.log_query(
                        channel="phone",
                        session_id=self._call_id,
                        query=transcript,
                        effective_query=stats.effective_query,
                        response=stats.full_text,
                        language=stats.detected_language,
                        answered=not stats.refused,
                        refused=stats.refused,
                        refusal_reason="voice_refusal" if stats.refused else "",
                        faq_cache_hit=stats.faq_cache_hit,
                        retrieve_ms=round(stats.retrieve_ms, 1),
                        total_ms=round((time.perf_counter() - t_turn_start) * 1000.0, 1),
                        ticket_id=turn_ticket_id,
                    )
                except Exception as exc:  # noqa: BLE001
                    LOGGER.warning("[%s] Failed logging phone query: %s", self._call_id, exc)
        except asyncio.CancelledError:
            cancel_event.set()
            self._player.stop_now()
            raise
        finally:
            filler_task.cancel()
            if not rag_task.done():
                cancel_event.set()
            self._last_activity_ts = time.monotonic()
            if self.state in (CallState.THINKING, CallState.SPEAKING):
                self.state = CallState.LISTENING

            self._log_record(
                {
                    "event": "turn",
                    "call_id": self._call_id,
                    "turn_id": turn_id,
                    "utterance_id": utterance_id,
                    "query": transcript,
                    "response": stats.full_text,
                    "language": stats.detected_language,
                    "language_locked": self._locked_language,
                    "stt_confidence": stt_confidence,
                    "asr_lang": asr_lang_hint,
                    "faq_cache_hit": stats.faq_cache_hit,
                    "refused": stats.refused,
                    "cancelled": stats.cancelled or cancel_event.is_set(),
                    "filler_played": filler_played,
                    "filler_text": filler_text_used,
                    "retrieve_ms": round(stats.retrieve_ms, 1),
                    "first_token_ms": round(stats.first_token_ms, 1) if stats.first_token_ms else None,
                    "first_sentence_ms": round(stats.first_sentence_ms, 1) if stats.first_sentence_ms else None,
                    "first_audio_ms": round(first_audio_ms, 1) if first_audio_ms else None,
                    "total_ms": round((time.perf_counter() - t_turn_start) * 1000.0, 1),
                    "ts": datetime.now().isoformat(timespec="seconds"),
                }
            )
            LOGGER.info(
                "[%s] Turn %d done: lang=%s retrieve=%.0fms first_audio=%sms cancelled=%s | Q=%r",
                self._call_id,
                turn_id,
                stats.detected_language,
                stats.retrieve_ms,
                f"{first_audio_ms:.0f}" if first_audio_ms is not None else "-",
                stats.cancelled or cancel_event.is_set(),
                transcript[:60],
            )

    async def run_call(
        self,
        call_id: str,
        stop_event: asyncio.Event,
        *,
        caller_label: str = "",
    ) -> None:
        """Run the complete conversation until the caller hangs up, says bye, or times out."""
        self._call_id = call_id
        self._caller_label = caller_label
        self._history = []
        self._session_lang = None
        self._locked_language = None
        self._reprompt_count = 0
        self._low_conf_streak = 0
        self._turn_counter = 0
        self._consecutive_refusals = 0
        self._spoken_escalation_notice = False
        self._topics = []
        self._refused_queries = []
        self._escalated = False
        self._faq_hits = 0
        self._first_audio_samples = []

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._cfg.log_dir.mkdir(parents=True, exist_ok=True)
        self._log_path = self._cfg.log_dir / f"{stamp}_{call_id}.jsonl"
        wav_path = self._cfg.log_dir / f"{stamp}_{call_id}_caller.wav"
        self._wav_path = wav_path

        call_start = time.monotonic()
        self._last_activity_ts = call_start
        self._call_started_iso = datetime.now().isoformat(timespec="seconds")
        self._log_record(
            {
                "event": "call_start",
                "call_id": call_id,
                "caller": caller_label,
                "ts": self._call_started_iso,
            }
        )

        self._capture.drain()
        if self._cfg.record_calls_wav:
            self._capture.start_recording(wav_path)

        stt = self._stt_factory(call_id)
        self._active_stt = stt
        pump_task: asyncio.Task | None = None
        event_task: asyncio.Task | None = None
        watchdog_task: asyncio.Task | None = None
        local_end = asyncio.Event()

        try:
            await stt.connect()

            zero_frame = b"\x00" * (self._cfg.stt_frame_samples * 2)

            def _is_half_duplex_muted() -> bool:
                if self._cfg.barge_in_enabled:
                    return self.state == CallState.GREETING and not self._cfg.barge_in_during_greeting
                return (
                    self.state in (CallState.GREETING, CallState.THINKING, CallState.SPEAKING, CallState.GOODBYE)
                    or self._player.is_playing
                    or self._player.ms_since_stopped < self._cfg.post_playback_guard_ms
                )

            async def _audio_pump() -> None:
                while not stop_event.is_set() and not local_end.is_set():
                    try:
                        frame = await asyncio.wait_for(self._capture.queue.get(), timeout=0.25)
                    except asyncio.TimeoutError:
                        continue
                    await stt.send_audio(zero_frame if _is_half_duplex_muted() else frame)

            async def _handle_stt_event(ev: SttEvent) -> None:
                # Never allow barge-in or stray audio to interrupt when half-duplex muted.
                if _is_half_duplex_muted():
                    return

                if ev.type == "speech_started":
                    self._last_activity_ts = time.monotonic()
                    self._reprompt_count = 0
                    barge_states = (
                        (CallState.SPEAKING, CallState.THINKING, CallState.GREETING)
                        if self._cfg.barge_in_during_greeting
                        else (CallState.SPEAKING, CallState.THINKING)
                    )
                    if (
                        self._cfg.barge_in_enabled
                        and self.state in barge_states
                        and self._player.ms_since_started >= self._cfg.barge_in_grace_ms
                    ):
                        self._cancel_active_turn("caller barge-in")
                        self.state = CallState.LISTENING
                    return

                if ev.type == "partial":
                    self._last_activity_ts = time.monotonic()
                    return

                if ev.type == "final":
                    text = (ev.text or "").strip()
                    if not text or len(text) < 2:
                        return
                    if is_system_announcement(text):
                        LOGGER.info("[%s] Ignoring system announcement: %r", call_id, text)
                        return

                    self._last_activity_ts = time.monotonic()
                    self._reprompt_count = 0
                    LOGGER.info(
                        "[%s] Caller said: %r (conf=%s, asr_lang=%s)",
                        call_id,
                        text,
                        ev.confidence,
                        ev.detected_language,
                    )

                    if ev.confidence is not None and ev.confidence < self._cfg.min_stt_confidence:
                        LOGGER.info(
                            "[%s] Dropped low-confidence STT (conf=%.3f < %.3f): %r",
                            call_id,
                            ev.confidence,
                            self._cfg.min_stt_confidence,
                            text,
                        )
                        self._log_record(
                            {
                                "event": "stt_dropped_low_conf",
                                "call_id": self._call_id,
                                "utterance_id": ev.utterance_id,
                                "text": text,
                                "confidence": ev.confidence,
                                "asr_lang": ev.detected_language,
                                "locked_language": self._locked_language,
                                "ts": datetime.now().isoformat(timespec="seconds"),
                            }
                        )
                        if self._locked_language is not None:
                            self._low_conf_streak += 1
                            if self._low_conf_streak >= self._cfg.low_conf_unlock_streak:
                                prev_lang = self._locked_language
                                self._low_conf_streak = 0
                                if self._active_turn_task is not None and not self._active_turn_task.done():
                                    self._cancel_active_turn("low_conf_unlock")
                                await self._unlock_call_language("repeated low-confidence utterances")
                                retry_text = {
                                    "english": self._cfg.low_conf_retry_english,
                                    "chhattisgarhi": self._cfg.low_conf_retry_chhattisgarhi,
                                }.get(prev_lang, self._cfg.low_conf_retry_hindi)
                                self.state = CallState.SPEAKING
                                await self._speak_fixed(retry_text, allow_barge_in=True)
                                await self._player.wait_until_drained(timeout=10.0)
                                if self.state == CallState.SPEAKING:
                                    self.state = CallState.LISTENING
                                self._last_activity_ts = time.monotonic()
                        return

                    self._low_conf_streak = 0

                    if is_goodbye_utterance(text):
                        self._cancel_active_turn("goodbye")
                        self.state = CallState.GOODBYE
                        await self._speak_fixed(self._cfg.goodbye_text, allow_barge_in=False)
                        local_end.set()
                        if self._on_request_hangup:
                            self._on_request_hangup()
                        return

                    switch_lang, is_pure_switch = detect_language_switch_request(text)
                    if switch_lang is not None:
                        if self._active_turn_task is not None and not self._active_turn_task.done():
                            self._cancel_active_turn("language switch")
                        await self._lock_call_language(switch_lang, force=True)
                        self._log_record(
                            {
                                "event": "language_switch",
                                "call_id": self._call_id,
                                "utterance_id": ev.utterance_id,
                                "language": switch_lang,
                                "pure_switch": is_pure_switch,
                                "text": text,
                                "ts": datetime.now().isoformat(timespec="seconds"),
                            }
                        )
                        if is_pure_switch:
                            reply = {
                                "english": self._cfg.lang_switch_reply_english,
                                "chhattisgarhi": self._cfg.lang_switch_reply_chhattisgarhi,
                            }.get(switch_lang, self._cfg.lang_switch_reply_hindi)
                            self.state = CallState.SPEAKING
                            await self._speak_fixed(reply, allow_barge_in=True)
                            await self._player.wait_until_drained(timeout=10.0)
                            if self.state == CallState.SPEAKING:
                                self.state = CallState.LISTENING
                            self._last_activity_ts = time.monotonic()
                            return

                    if is_hello_only_utterance(text):
                        if self._active_turn_task is not None and not self._active_turn_task.done():
                            self._cancel_active_turn("hello")
                        lang = self._locked_language or detect_query_language(
                            text, hint_lang=ev.detected_language, session_lang=self._session_lang
                        )
                        if lang == "chhattisgarhi":
                            await self._lock_call_language("chhattisgarhi", force=True)
                            reply = self._cfg.quick_hello_reply_chhattisgarhi
                        elif lang == "english":
                            reply = self._cfg.quick_hello_reply_english
                        else:
                            reply = self._cfg.quick_hello_reply_hindi
                        self.state = CallState.SPEAKING
                        await self._speak_fixed(reply, allow_barge_in=True)
                        await self._player.wait_until_drained(timeout=10.0)
                        if self.state == CallState.SPEAKING:
                            self.state = CallState.LISTENING
                        self._last_activity_ts = time.monotonic()
                        return

                    if detect_escalation_request(text):
                        if self._active_turn_task is not None and not self._active_turn_task.done():
                            self._cancel_active_turn("caller escalation request")
                        esc_lang = self._locked_language or detect_query_language(
                            text, hint_lang=ev.detected_language, session_lang=self._session_lang
                        )
                        self._topics.append(text)
                        self._record_escalation_ticket(
                            language=esc_lang,
                            reason="caller_requested_human",
                            query=text,
                        )
                        self.state = CallState.SPEAKING
                        await self._speak_fixed(self._escalation_reply_for(esc_lang), allow_barge_in=True)
                        await self._player.wait_until_drained(timeout=15.0)
                        if self.state == CallState.SPEAKING:
                            self.state = CallState.LISTENING
                        self._last_activity_ts = time.monotonic()
                        return

                    if (
                        self._locked_language in ("hindi", "english")
                        and (ev.detected_language == "hne" or is_chhattisgarhi(text))
                        and (ev.confidence is None or ev.confidence >= self._cfg.min_lock_confidence)
                    ):
                        await self._lock_call_language("chhattisgarhi", force=True)

                    if self._active_turn_task is not None and not self._active_turn_task.done():
                        self._cancel_active_turn("new utterance")

                    self._active_turn_task = asyncio.create_task(
                        self._run_turn(
                            text,
                            ev.utterance_id,
                            asr_lang_hint=ev.detected_language,
                            stt_confidence=ev.confidence,
                        )
                    )
                    return

                if ev.type in ("error", "session_rejected"):
                    LOGGER.warning("[%s] STT %s: %s", call_id, ev.type, ev.error_message)

            async def _stt_reader() -> None:
                async for ev in stt.events():
                    if stop_event.is_set() or local_end.is_set():
                        break
                    await _handle_stt_event(ev)

            async def _timers() -> None:
                while not stop_event.is_set() and not local_end.is_set():
                    await asyncio.sleep(0.5)
                    now = time.monotonic()

                    # 1) Max call duration guardrail (5 minutes)
                    if now - call_start >= self._cfg.max_call_duration_s:
                        LOGGER.info("[%s] Max call duration reached", call_id)
                        self._cancel_active_turn("max duration")
                        self.state = CallState.GOODBYE
                        await self._speak_fixed(self._cfg.max_duration_text, allow_barge_in=False)
                        local_end.set()
                        if self._on_request_hangup:
                            self._on_request_hangup()
                        return

                    # 2) Silence reprompt while waiting for caller
                    if (
                        self.state == CallState.LISTENING
                        and not self._player.is_playing
                        and now - self._last_activity_ts >= self._cfg.reprompt_silence_s
                    ):
                        self._last_activity_ts = now
                        self._reprompt_count += 1
                        if self._reprompt_count > self._cfg.max_reprompts:
                            LOGGER.info("[%s] Caller silent after %d reprompts; ending", call_id, self._cfg.max_reprompts)
                            self.state = CallState.GOODBYE
                            await self._speak_fixed(self._cfg.goodbye_text, allow_barge_in=False)
                            local_end.set()
                            if self._on_request_hangup:
                                self._on_request_hangup()
                            return
                        LOGGER.info("[%s] Reprompting silent caller (%d/%d)", call_id, self._reprompt_count, self._cfg.max_reprompts)
                        self.state = CallState.SPEAKING
                        await self._speak_fixed(self._cfg.reprompt_text, allow_barge_in=True)
                        await self._player.wait_until_drained(timeout=15.0)
                        if self.state == CallState.SPEAKING:
                            self.state = CallState.LISTENING
                        self._last_activity_ts = time.monotonic()

            pump_task = asyncio.create_task(_audio_pump())
            event_task = asyncio.create_task(_stt_reader())
            watchdog_task = asyncio.create_task(_timers())

            # Play full greeting without interruption (barge-in disabled during GREETING by default)
            self.state = CallState.GREETING
            LOGGER.info("[%s] Playing Hindi greeting...", call_id)
            await self._speak_fixed(
                self._cfg.greeting_text,
                allow_barge_in=self._cfg.barge_in_during_greeting,
            )
            await self._player.wait_until_drained(timeout=25.0)
            if self.state == CallState.GREETING:
                self.state = CallState.LISTENING
            self._last_activity_ts = time.monotonic()

            # Block until caller hangs up (`stop_event`) or controller finishes (`local_end`)
            wait_stop = asyncio.create_task(stop_event.wait())
            wait_local = asyncio.create_task(local_end.wait())
            done, pending = await asyncio.wait(
                {wait_stop, wait_local}, return_when=asyncio.FIRST_COMPLETED
            )
            for p in pending:
                p.cancel()
        finally:
            self.state = CallState.ENDED
            self._cancel_active_turn("call ended")
            for task in (pump_task, event_task, watchdog_task, self._active_turn_task):
                if task is not None and not task.done():
                    task.cancel()
            await stt.close()
            self._active_stt = None
            self._capture.stop_recording()
            duration_s = round(time.monotonic() - call_start, 2)
            ended_iso = datetime.now().isoformat(timespec="seconds")
            primary_lang = self._locked_language or self._session_lang or self._cfg.default_language
            avg_fa = (
                round(sum(self._first_audio_samples) / len(self._first_audio_samples), 1)
                if self._first_audio_samples
                else None
            )
            try:
                self._helpdesk_store.save_call_summary(
                    call_id=call_id,
                    caller_label=caller_label,
                    started_at=self._call_started_iso or ended_iso,
                    ended_at=ended_iso,
                    duration_s=duration_s,
                    turns=self._turn_counter,
                    primary_language=primary_lang,
                    locked_language=self._locked_language,
                    topics=self._topics,
                    refused_queries=self._refused_queries,
                    escalated=self._escalated,
                    faq_hits=self._faq_hits,
                    avg_first_audio_ms=avg_fa,
                    log_jsonl_path=str(self._log_path) if self._log_path else "",
                    wav_path=str(self._wav_path) if (self._wav_path and self._wav_path.exists()) else "",
                )
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("[%s] Failed saving post-call summary: %s", call_id, exc)
            self._log_record(
                {
                    "event": "call_end",
                    "call_id": call_id,
                    "duration_s": duration_s,
                    "turns": self._turn_counter,
                    "ts": ended_iso,
                }
            )
            LOGGER.info("[%s] Call ended (%.1fs, %d turn(s))", call_id, duration_s, self._turn_counter)
