"""Unit tests for phone_bridge resampler, goodbye detector, and CallController state machine."""
from __future__ import annotations

import asyncio
import io
import threading
from pathlib import Path

import numpy as np
import soundfile as sf

from app.voice_pipeline import VoiceTurnStats
from phone_bridge.audio_in import FrameResampler
from phone_bridge.call_controller import (
    CallController,
    CallState,
    detect_language_switch_request,
    is_goodbye_utterance,
    is_hello_only_utterance,
    is_system_announcement,
)
from phone_bridge.config import BridgeConfig
from phone_bridge.stt_client import SttEvent


def _dummy_wav(seconds: float = 0.05, rate: int = 22050) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(seconds * rate), dtype=np.float32), rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class _FakeCapture:
    def __init__(self) -> None:
        self.queue: asyncio.Queue[bytes] = asyncio.Queue()

    def drain(self) -> None:
        pass

    def start_recording(self, _path: Path) -> None:
        pass

    def stop_recording(self) -> None:
        pass


class _FakePlayer:
    def __init__(self) -> None:
        self.enqueued: list[bytes] = []
        self.stopped_count = 0
        self._playing = False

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
        self.enqueued.append(wav_bytes)
        return 0.05

    def stop_now(self) -> None:
        self.stopped_count += 1
        self._playing = False

    async def wait_until_drained(self, timeout: float | None = None) -> bool:
        return True


class _FakeTts:
    def __init__(self) -> None:
        self.texts: list[str] = []
        self._wav = _dummy_wav()

    async def synthesize(self, text: str, *, voice: str | None = None) -> bytes | None:
        self.texts.append(text)
        return self._wav


class _FakeStt:
    def __init__(self, scripted_events: list[tuple[float, SttEvent]]) -> None:
        self._scripted = scripted_events
        self.closed = False
        self.locked_languages: list[str] = []

    async def connect(self) -> None:
        pass

    async def send_audio(self, _frame: bytes) -> None:
        pass

    async def set_language(self, stt_lang: str) -> None:
        self.locked_languages.append(stt_lang)

    async def events(self):
        for delay, ev in self._scripted:
            await asyncio.sleep(delay)
            yield ev

    async def close(self) -> None:
        self.closed = True


class _FakePipeline:
    def __init__(self, delay_s: float = 0.0) -> None:
        self.queries: list[str] = []
        self.lang_hints: list[str | None] = []
        self.delay_s = delay_s

    def stream_answer(
        self,
        query: str,
        chat_history=None,
        *,
        lang_hint=None,
        session_lang=None,
        phone_mode=True,
        cancel_event: threading.Event | None = None,
        stats_out: VoiceTurnStats | None = None,
    ):
        self.queries.append(query)
        self.lang_hints.append(lang_hint)
        if self.delay_s:
            import time

            time.sleep(self.delay_s)
        if cancel_event and cancel_event.is_set():
            if stats_out:
                stats_out.cancelled = True
            return
        reply = f"जवाब: {query}"
        if stats_out:
            stats_out.detected_language = "hindi"
            stats_out.full_text = reply
        yield reply


def test_frame_resampler_produces_exact_512_sample_pcm16_frames():
    resampler = FrameResampler(src_rate=48000, dst_rate=16000, frame_samples=512)
    # 0.16 s at 48 kHz = 7680 samples -> 2560 samples at 16 kHz = 5 exact 512-sample frames
    block = (0.25 * np.sin(2 * np.pi * 440 * np.arange(7680) / 48000)).astype(np.float32)
    frames = []
    for i in range(0, block.size, 960):  # 20 ms chunks
        frames.extend(resampler.push(block[i : i + 960]))

    assert len(frames) >= 4
    assert all(len(f) == 1024 for f in frames)  # 512 samples * 2 bytes


def test_is_goodbye_utterance():
    assert is_goodbye_utterance("धन्यवाद")
    assert is_goodbye_utterance("ठीक है धन्यवाद, बाय")
    assert is_goodbye_utterance("okay thank you bye")
    assert not is_goodbye_utterance("बीटेक की फीस क्या है?")
    assert not is_goodbye_utterance("धन्यवाद, एक और सवाल पूछना था हॉस्टल के बारे में")


def test_call_controller_qa_and_goodbye(tmp_path):
    cfg = BridgeConfig(
        log_dir=tmp_path,
        record_calls_wav=False,
        filler_delay_s=5.0,
        reprompt_silence_s=30.0,
        max_call_duration_s=30.0,
    )
    scripted = [
        (0.05, SttEvent(type="final", session_id="c1", text="बीटेक सीएसई की फीस कितनी है?", utterance_id=1)),
        (0.15, SttEvent(type="final", session_id="c1", text="ठीक है धन्यवाद, बाय", utterance_id=2)),
    ]
    hung_up = []
    tts = _FakeTts()
    player = _FakePlayer()
    pipeline = _FakePipeline()
    ctrl = CallController(
        cfg,
        pipeline,
        _FakeCapture(),
        player,
        tts,
        stt_factory=lambda _sid: _FakeStt(scripted),
        on_request_hangup=lambda: hung_up.append(True),
    )

    asyncio.run(ctrl.run_call("c1", asyncio.Event(), caller_label="test"))

    assert ctrl.state == CallState.ENDED
    assert pipeline.queries == ["बीटेक सीएसई की फीस कितनी है?"]
    assert cfg.greeting_text in tts.texts
    assert cfg.goodbye_text in tts.texts
    assert hung_up == [True]
    assert list(tmp_path.glob("*.jsonl"))


def test_call_controller_barge_in_cancels_playback(tmp_path):
    cfg = BridgeConfig(
        log_dir=tmp_path,
        record_calls_wav=False,
        barge_in_enabled=True,
        barge_in_grace_ms=0,
        filler_delay_s=5.0,
        reprompt_silence_s=30.0,
    )
    scripted = [
        (0.02, SttEvent(type="final", session_id="c2", text="पहला सवाल", utterance_id=1)),
        (0.05, SttEvent(type="speech_started", session_id="c2", interrupt_previous_response=True)),
        (0.10, SttEvent(type="final", session_id="c2", text="बाय", utterance_id=2)),
    ]
    player = _FakePlayer()
    pipeline = _FakePipeline(delay_s=0.15)
    ctrl = CallController(
        cfg,
        pipeline,
        _FakeCapture(),
        player,
        _FakeTts(),
        stt_factory=lambda _sid: _FakeStt(scripted),
    )

    asyncio.run(ctrl.run_call("c2", asyncio.Event()))

    assert player.stopped_count >= 2  # barge-in stop + goodbye/cleanup stop


def test_system_announcement_and_hello_helpers():
    assert is_system_announcement("This call is now being recorded.")
    assert is_system_announcement("Call recording has ended.")
    assert not is_system_announcement("BTech CSE fees kitni hai?")
    assert is_hello_only_utterance("Hello!")
    assert is_hello_only_utterance("हेलो")
    assert not is_hello_only_utterance("Hello, what are the fees?")


def test_filler_plays_immediately_and_varies_without_repeating(tmp_path):
    cfg = BridgeConfig(
        log_dir=tmp_path,
        record_calls_wav=False,
        filler_delay_s=0.0,
        reprompt_silence_s=30.0,
    )
    scripted = [
        (0.05, SttEvent(type="final", session_id="c3", text="बीटेक की फीस क्या है?", utterance_id=1)),
        (0.25, SttEvent(type="final", session_id="c3", text="हॉस्टल की फीस क्या है?", utterance_id=2)),
        (0.45, SttEvent(type="final", session_id="c3", text="कैंपस कहाँ है?", utterance_id=3)),
        (0.65, SttEvent(type="final", session_id="c3", text="बाय", utterance_id=4)),
    ]
    tts = _FakeTts()
    ctrl = CallController(
        cfg,
        _FakePipeline(delay_s=0.05),
        _FakeCapture(),
        _FakePlayer(),
        tts,
        stt_factory=lambda _sid: _FakeStt(scripted),
    )

    asyncio.run(ctrl.run_call("c3", asyncio.Event()))

    fillers_used = [t for t in tts.texts if t in cfg.filler_phrases_hindi]
    assert len(fillers_used) == 3
    # Consecutive fillers must never be identical
    assert fillers_used[0] != fillers_used[1]
    assert fillers_used[1] != fillers_used[2]


def test_barge_in_disabled_during_greeting_and_ignores_recording_notice(tmp_path):
    cfg = BridgeConfig(
        log_dir=tmp_path,
        record_calls_wav=False,
        barge_in_during_greeting=False,
        reprompt_silence_s=30.0,
    )

    class _SlowGreetingPlayer(_FakePlayer):
        def __init__(self) -> None:
            super().__init__()
            self._greeting_done = False

        async def wait_until_drained(self, timeout: float | None = None) -> bool:
            if not self._greeting_done:
                await asyncio.sleep(0.08)
                self._greeting_done = True
            return True

    scripted = [
        # Arrives mid-greeting: must be ignored, NOT barge-in
        (0.02, SttEvent(type="speech_started", session_id="c4", interrupt_previous_response=True)),
        (0.04, SttEvent(type="final", session_id="c4", text="शोर", utterance_id=1)),
        # After greeting finishes: dialer recording announcement must be ignored
        (0.08, SttEvent(type="final", session_id="c4", text="This call is now being recorded.", utterance_id=2)),
        (0.05, SttEvent(type="final", session_id="c4", text="बाय", utterance_id=3)),
    ]
    player = _SlowGreetingPlayer()
    pipeline = _FakePipeline()
    ctrl = CallController(
        cfg,
        pipeline,
        _FakeCapture(),
        player,
        _FakeTts(),
        stt_factory=lambda _sid: _FakeStt(scripted),
    )

    asyncio.run(ctrl.run_call("c4", asyncio.Event()))

    assert pipeline.queries == []
    # Only the final goodbye + cleanup stop_now calls, zero barge-in stops during greeting
    assert player.stopped_count == 2


def test_language_locks_stt_and_reply_after_turn1(tmp_path):
    cfg = BridgeConfig(
        log_dir=tmp_path,
        record_calls_wav=False,
        lock_language_after_turn1=True,
        filler_delay_s=5.0,
        reprompt_silence_s=30.0,
    )
    scripted = [
        (0.05, SttEvent(type="final", session_id="c5", text="बीटेक सीएसई की फीस कितनी है?", utterance_id=1, detected_language="hi")),
        (0.20, SttEvent(type="final", session_id="c5", text="hostel facilities?", utterance_id=2)),
        (0.35, SttEvent(type="final", session_id="c5", text="बाय", utterance_id=3)),
    ]
    fake_stt = _FakeStt(scripted)
    pipeline = _FakePipeline()
    ctrl = CallController(
        cfg,
        pipeline,
        _FakeCapture(),
        _FakePlayer(),
        _FakeTts(),
        stt_factory=lambda _sid: fake_stt,
    )

    asyncio.run(ctrl.run_call("c5", asyncio.Event()))

    assert fake_stt.locked_languages == ["hi"]
    assert pipeline.lang_hints == ["hindi", "hindi"]


def test_barge_in_disabled_globally_by_default(tmp_path):
    cfg = BridgeConfig(
        log_dir=tmp_path,
        record_calls_wav=False,
        filler_delay_s=5.0,
        reprompt_silence_s=30.0,
    )
    assert cfg.barge_in_enabled is False

    scripted = [
        (0.02, SttEvent(type="final", session_id="c6", text="पहला सवाल", utterance_id=1)),
        # Arrives while turn 1 is still thinking (delay_s=0.15): must be ignored, NOT cancel turn 1
        (0.04, SttEvent(type="speech_started", session_id="c6", interrupt_previous_response=True)),
        (0.06, SttEvent(type="final", session_id="c6", text="शोर बीच में", utterance_id=2)),
        (0.20, SttEvent(type="final", session_id="c6", text="बाय", utterance_id=3)),
    ]
    player = _FakePlayer()
    pipeline = _FakePipeline(delay_s=0.15)
    ctrl = CallController(
        cfg,
        pipeline,
        _FakeCapture(),
        player,
        _FakeTts(),
        stt_factory=lambda _sid: _FakeStt(scripted),
    )

    asyncio.run(ctrl.run_call("c6", asyncio.Event()))

    assert pipeline.queries == ["पहला सवाल"]
    assert player.stopped_count == 2  # only goodbye + call cleanup, zero barge-in cancellations


def test_call2_regression_low_conf_noise_never_locks_and_chhattisgarhi_locks_hne(tmp_path):
    cfg = BridgeConfig(
        log_dir=tmp_path,
        record_calls_wav=False,
        filler_delay_s=5.0,
        reprompt_silence_s=30.0,
    )
    scripted = [
        (
            0.05,
            SttEvent(
                type="final",
                session_id="c7",
                text="Yeah, I'm gonna hear you today.",
                confidence=0.0,
                utterance_id=1,
                detected_language="en",
            ),
        ),
        (
            0.15,
            SttEvent(
                type="final",
                session_id="c7",
                text="हॉस्टल के फीस कतेक हावे?",
                confidence=0.90,
                utterance_id=2,
                detected_language="hne",
            ),
        ),
        (0.30, SttEvent(type="final", session_id="c7", text="बाय", confidence=0.9, utterance_id=3)),
    ]
    fake_stt = _FakeStt(scripted)
    pipeline = _FakePipeline()
    ctrl = CallController(
        cfg,
        pipeline,
        _FakeCapture(),
        _FakePlayer(),
        _FakeTts(),
        stt_factory=lambda _sid: fake_stt,
    )

    asyncio.run(ctrl.run_call("c7", asyncio.Event()))

    assert pipeline.queries == ["हॉस्टल के फीस कतेक हावे?"]
    assert fake_stt.locked_languages == ["hne"]
    assert pipeline.lang_hints == ["chhattisgarhi"]


def test_medium_low_confidence_answers_without_locking_until_confident_turn(tmp_path):
    cfg = BridgeConfig(
        log_dir=tmp_path,
        record_calls_wav=False,
        filler_delay_s=5.0,
        reprompt_silence_s=30.0,
    )
    scripted = [
        (
            0.05,
            SttEvent(
                type="final",
                session_id="c8",
                text="What are the fees?",
                confidence=0.25,
                utterance_id=1,
                detected_language="en",
            ),
        ),
        (
            0.20,
            SttEvent(
                type="final",
                session_id="c8",
                text="बीटेक सीएसई की फीस कितनी है?",
                confidence=0.85,
                utterance_id=2,
                detected_language="hi",
            ),
        ),
        (0.35, SttEvent(type="final", session_id="c8", text="बाय", confidence=0.9, utterance_id=3)),
    ]
    fake_stt = _FakeStt(scripted)
    pipeline = _FakePipeline()
    ctrl = CallController(
        cfg,
        pipeline,
        _FakeCapture(),
        _FakePlayer(),
        _FakeTts(),
        stt_factory=lambda _sid: fake_stt,
    )

    asyncio.run(ctrl.run_call("c8", asyncio.Event()))

    assert len(pipeline.queries) == 2
    assert fake_stt.locked_languages == ["hi"]


def test_repeated_low_conf_while_locked_unlocks_stt_to_auto(tmp_path):
    cfg = BridgeConfig(
        log_dir=tmp_path,
        record_calls_wav=False,
        filler_delay_s=5.0,
        reprompt_silence_s=30.0,
        low_conf_unlock_streak=2,
    )
    scripted = [
        (
            0.05,
            SttEvent(
                type="final",
                session_id="c9",
                text="Can you tell me about Dr. Santosh Kumar?",
                confidence=0.88,
                utterance_id=1,
                detected_language="en",
            ),
        ),
        (
            0.20,
            SttEvent(
                type="final",
                session_id="c9",
                text="garbled one",
                confidence=0.05,
                utterance_id=2,
                detected_language="en",
            ),
        ),
        (
            0.30,
            SttEvent(
                type="final",
                session_id="c9",
                text="garbled two",
                confidence=0.04,
                utterance_id=3,
                detected_language="en",
            ),
        ),
        (0.45, SttEvent(type="final", session_id="c9", text="बाय", confidence=0.9, utterance_id=4)),
    ]
    fake_stt = _FakeStt(scripted)
    tts = _FakeTts()
    pipeline = _FakePipeline()
    ctrl = CallController(
        cfg,
        pipeline,
        _FakeCapture(),
        _FakePlayer(),
        tts,
        stt_factory=lambda _sid: fake_stt,
    )

    asyncio.run(ctrl.run_call("c9", asyncio.Event()))

    assert fake_stt.locked_languages == ["en", "auto"]
    assert cfg.low_conf_retry_english in tts.texts
    assert pipeline.queries == ["Can you tell me about Dr. Santosh Kumar?"]


def test_mid_call_language_switches_pure_and_combined_and_state_name_guard(tmp_path):
    assert detect_language_switch_request("छत्तीसगढ़ में कितने कॉलेज हैं?") == (None, False)
    assert detect_language_switch_request("छत्तीसगढ़ी में बताओ") == ("chhattisgarhi", True)
    assert detect_language_switch_request("Speak in English") == ("english", True)
    assert detect_language_switch_request("हिंदी में बात करो") == ("hindi", True)
    assert detect_language_switch_request("छत्तीसगढ़ी में बताओ बीटेक की फीस कितनी है?") == (
        "chhattisgarhi",
        False,
    )
    assert detect_language_switch_request("इंग्लिश में बताओ हॉस्टल फीस कितनी है?") == (
        "english",
        False,
    )

    cfg = BridgeConfig(
        log_dir=tmp_path,
        record_calls_wav=False,
        filler_delay_s=5.0,
        reprompt_silence_s=30.0,
    )

    # 1) Pure language switches confirm without calling RAG
    pure_script = [
        (0.05, SttEvent(type="final", session_id="c10a", text="छत्तीसगढ़ी में बताओ", confidence=0.8, utterance_id=1)),
        (0.15, SttEvent(type="final", session_id="c10a", text="Speak in English", confidence=0.8, utterance_id=2)),
        (0.25, SttEvent(type="final", session_id="c10a", text="हिंदी में बात करो", confidence=0.8, utterance_id=3)),
        (0.35, SttEvent(type="final", session_id="c10a", text="बाय", confidence=0.9, utterance_id=4)),
    ]
    pure_stt = _FakeStt(pure_script)
    pure_tts = _FakeTts()
    pure_pipeline = _FakePipeline()
    ctrl_pure = CallController(
        cfg,
        pure_pipeline,
        _FakeCapture(),
        _FakePlayer(),
        pure_tts,
        stt_factory=lambda _sid: pure_stt,
    )
    asyncio.run(ctrl_pure.run_call("c10a", asyncio.Event()))

    assert pure_pipeline.queries == []
    assert pure_stt.locked_languages == ["hne", "en", "hi"]
    assert cfg.lang_switch_reply_chhattisgarhi in pure_tts.texts
    assert cfg.lang_switch_reply_english in pure_tts.texts
    assert cfg.lang_switch_reply_hindi in pure_tts.texts

    # 2) Combined switch + question switches STT AND answers the question in target language
    combined_script = [
        (
            0.05,
            SttEvent(
                type="final",
                session_id="c10b",
                text="छत्तीसगढ़ी में बताओ बीटेक की फीस कितनी है?",
                confidence=0.8,
                utterance_id=1,
            ),
        ),
        (
            0.20,
            SttEvent(
                type="final",
                session_id="c10b",
                text="इंग्लिश में बताओ हॉस्टल फीस कितनी है?",
                confidence=0.8,
                utterance_id=2,
            ),
        ),
        (0.35, SttEvent(type="final", session_id="c10b", text="बाय", confidence=0.9, utterance_id=3)),
    ]
    combined_stt = _FakeStt(combined_script)
    combined_pipeline = _FakePipeline()
    ctrl_combined = CallController(
        cfg,
        combined_pipeline,
        _FakeCapture(),
        _FakePlayer(),
        _FakeTts(),
        stt_factory=lambda _sid: combined_stt,
    )
    asyncio.run(ctrl_combined.run_call("c10b", asyncio.Event()))

    assert combined_stt.locked_languages == ["hne", "en"]
    assert combined_pipeline.lang_hints == ["chhattisgarhi", "english"]
    assert len(combined_pipeline.queries) == 2


def test_jai_johar_hello_locks_chhattisgarhi(tmp_path):
    cfg = BridgeConfig(
        log_dir=tmp_path,
        record_calls_wav=False,
        filler_delay_s=5.0,
        reprompt_silence_s=30.0,
    )
    scripted = [
        (0.05, SttEvent(type="final", session_id="c11", text="जय जोहार", confidence=0.85, utterance_id=1)),
        (0.20, SttEvent(type="final", session_id="c11", text="बाय", confidence=0.9, utterance_id=2)),
    ]
    fake_stt = _FakeStt(scripted)
    tts = _FakeTts()
    pipeline = _FakePipeline()
    ctrl = CallController(
        cfg,
        pipeline,
        _FakeCapture(),
        _FakePlayer(),
        tts,
        stt_factory=lambda _sid: fake_stt,
    )

    asyncio.run(ctrl.run_call("c11", asyncio.Event()))

    assert fake_stt.locked_languages == ["hne"]
    assert cfg.quick_hello_reply_chhattisgarhi in tts.texts
    assert pipeline.queries == []
