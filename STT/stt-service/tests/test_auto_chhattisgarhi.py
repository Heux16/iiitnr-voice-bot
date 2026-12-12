"""Unit tests for Smart Auto-Detect Chhattisgarhi scoring and MMS fallback."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.asr as asr_mod
import src.session as session_mod
from src.asr import (
    Transcript,
    chhattisgarhi_dialect_score,
    is_chhattisgarhi_text,
    logprob_to_confidence,
    transcribe_auto_with_mms_fallback,
)


def _speech_audio(seconds: float = 1.0, rate: int = 16000) -> np.ndarray:
    return np.full(int(seconds * rate), 0.2, dtype=np.float32)


def test_chhattisgarhi_dialect_scorer_distinguishes_dialect_from_hindi_and_ctc_drops():
    assert chhattisgarhi_dialect_score("एमटेक बर हॉस्टल के फीस कतेक हावे?") >= 6.0
    assert is_chhattisgarhi_text("एमटेक बर हॉस्टल के फीस कतेक हावे?") is True

    assert chhattisgarhi_dialect_score("बीटेक सीएसई की फीस कितनी है?") == 0.0
    assert is_chhattisgarhi_text("बीटेक सीएसई की फीस कितनी है?") is False

    # Standard Hindi where CTC only drops 'में' -> 'म' and 'है' -> 'हे' must NOT trigger MMS
    assert chhattisgarhi_dialect_score("कॉलेज म कितनी फीस हे") == 1.0
    assert is_chhattisgarhi_text("कॉलेज म कितनी फीस हे") is False

    # Loanwords ending in 'िस' and CTC stutters must not false-trigger
    assert is_chhattisgarhi_text("ऑफिस की नोटिस और फीस") is False
    assert is_chhattisgarhi_text("म म म") is False


def test_auto_detect_skips_mms_on_high_conf_english():
    class _WhisperStub:
        def transcribe(self, audio, *, fast, language=None, vad_filter=None):
            return Transcript(
                text="What are the BTech CSE fees?",
                avg_logprob=-0.10,
                no_speech_prob=0.01,
                inference_ms=25.0,
                detected_language="en",
            )

    mms_calls = 0

    class _MmsStub:
        def transcribe(self, audio, *, fast, language=None, vad_filter=None):
            nonlocal mms_calls
            mms_calls += 1
            return Transcript(
                text="वाट आर द फीस",
                avg_logprob=0.0,
                no_speech_prob=0.0,
                inference_ms=120.0,
                detected_language="hne",
            )

    res = transcribe_auto_with_mms_fallback(
        _speech_audio(),
        whisper_engine=_WhisperStub(),
        mms_engine=_MmsStub(),
        fast=False,
    )
    assert res.text == "What are the BTech CSE fees?"
    assert res.detected_language == "en"
    assert mms_calls == 0


def test_auto_detect_keeps_whisper_for_standard_hindi():
    class _WhisperStub:
        def transcribe(self, audio, *, fast, language=None, vad_filter=None):
            return Transcript(
                text="बीटेक सीएसई की फीस कितनी है?",
                avg_logprob=-0.10,
                no_speech_prob=0.01,
                inference_ms=30.0,
                detected_language="hi",
            )

    mms_calls = 0

    class _MmsStub:
        def transcribe(self, audio, *, fast, language=None, vad_filter=None):
            nonlocal mms_calls
            mms_calls += 1
            return Transcript(
                text="बीटेक सीएसई के फीस कितनी हे",
                avg_logprob=0.0,
                no_speech_prob=0.0,
                inference_ms=110.0,
                detected_language="hne",
            )

    res = transcribe_auto_with_mms_fallback(
        _speech_audio(),
        whisper_engine=_WhisperStub(),
        mms_engine=_MmsStub(),
        fast=False,
    )
    assert mms_calls == 1
    assert res.detected_language == "hi"
    assert res.text == "बीटेक सीएसई की फीस कितनी है?"


def test_auto_detect_switches_to_mms_when_whisper_normalizes_chhattisgarhi():
    class _WhisperStub:
        def transcribe(self, audio, *, fast, language=None, vad_filter=None):
            return Transcript(
                text="हॉस्टल की फीस कितनी है?",
                avg_logprob=-0.35,  # conf = 0.65
                no_speech_prob=0.05,
                inference_ms=40.0,
                detected_language="hi",
            )

    class _MmsStub:
        def transcribe(self, audio, *, fast, language=None, vad_filter=None):
            return Transcript(
                text="हॉस्टल के फीस कतेक हावे",
                avg_logprob=0.0,
                no_speech_prob=0.0,
                inference_ms=140.0,
                detected_language="hne",
            )

    res = transcribe_auto_with_mms_fallback(
        _speech_audio(),
        whisper_engine=_WhisperStub(),
        mms_engine=_MmsStub(),
        fast=False,
    )
    assert res.detected_language == "hne"
    assert res.text == "हॉस्टल के फीस कतेक हावे"
    assert round(logprob_to_confidence(res.avg_logprob), 2) == 0.90


def test_auto_detect_recovers_whisper_garbled_chhattisgarhi_and_skips_partials():
    class _WhisperStub:
        def transcribe(self, audio, *, fast, language=None, vad_filter=None):
            return Transcript(
                text="क्या है अगरी है?",
                avg_logprob=-0.93,  # conf = 0.07
                no_speech_prob=0.20,
                inference_ms=45.0,
                detected_language="en",
            )

    mms_calls = 0

    class _MmsStub:
        def transcribe(self, audio, *, fast, language=None, vad_filter=None):
            nonlocal mms_calls
            mms_calls += 1
            return Transcript(
                text="हॉस्टल के फीस कतेक हावे",
                avg_logprob=0.0,
                no_speech_prob=0.0,
                inference_ms=130.0,
                detected_language="hne",
            )

    partial_res = transcribe_auto_with_mms_fallback(
        _speech_audio(),
        whisper_engine=_WhisperStub(),
        mms_engine=_MmsStub(),
        fast=True,
    )
    assert partial_res.detected_language == "en"
    assert mms_calls == 0

    final_res = transcribe_auto_with_mms_fallback(
        _speech_audio(),
        whisper_engine=_WhisperStub(),
        mms_engine=_MmsStub(),
        fast=False,
    )
    assert mms_calls == 1
    assert final_res.detected_language == "hne"
    assert final_res.text == "हॉस्टल के फीस कतेक हावे"
    assert round(logprob_to_confidence(final_res.avg_logprob), 2) == 0.90


def test_session_run_asr_uses_mms_fallback_only_in_auto_mode(monkeypatch):
    whisper_calls = []
    mms_calls = []

    class _WhisperStub:
        def transcribe(self, audio, *, fast, language=None, vad_filter=None):
            whisper_calls.append(language)
            return Transcript(
                text="हॉस्टल की फीस कितनी है?",
                avg_logprob=-0.35,
                no_speech_prob=0.05,
                inference_ms=20.0,
                detected_language="hi",
            )

    class _MmsStub:
        def transcribe(self, audio, *, fast, language=None, vad_filter=None):
            mms_calls.append(language)
            return Transcript(
                text="हॉस्टल के फीस कतेक हावे",
                avg_logprob=0.0,
                no_speech_prob=0.0,
                inference_ms=90.0,
                detected_language="hne",
            )

    whisper_stub = _WhisperStub()
    mms_stub = _MmsStub()

    monkeypatch.setattr(session_mod, "is_mms_loaded", lambda: True)
    monkeypatch.setattr(
        session_mod,
        "get_engine",
        lambda lang="auto": mms_stub if lang == "hne" else whisper_stub,
    )
    monkeypatch.setattr(asr_mod, "is_mms_loaded", lambda: True)

    s = session_mod.SttSession("s-auto")
    res_auto = s._run_asr(_speech_audio(), fast=False)
    assert res_auto.detected_language == "hne"
    assert len(mms_calls) == 1

    s.set_language("hi")
    res_hi = s._run_asr(_speech_audio(), fast=False)
    assert res_hi.detected_language == "hi"
    assert len(mms_calls) == 1

    s.set_language("en")
    s._run_asr(_speech_audio(), fast=False)
    assert len(mms_calls) == 1
    assert whisper_calls == ["auto", "hi", "en"]
