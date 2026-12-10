"""Unit tests for STT latency optimizations (preloading, local_files_only, beam_size=1, vad_filter bypass)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.asr as asr_mod
from src.config import settings


def test_default_config_latency_settings():
    assert settings.ASR_COMPUTE_TYPE == "int8_float16"
    assert settings.ASR_FINAL_BEAM_SIZE == 1
    assert settings.PRELOAD_MMS is True
    assert settings.MMS_LOCAL_FILES_ONLY is True


def test_faster_whisper_uses_beam1_and_skips_silero_vad_when_disabled():
    captured_calls = []

    class _FakeWhisperModel:
        def transcribe(self, audio, **kwargs):
            captured_calls.append((len(audio), kwargs))
            seg = SimpleNamespace(text="IIIT Naya Raipur fees", avg_logprob=-0.1, no_speech_prob=0.01)
            info = SimpleNamespace(language="en")
            return [seg], info

    engine = asr_mod.FasterWhisperEngine.__new__(asr_mod.FasterWhisperEngine)
    engine._model = _FakeWhisperModel()

    # 3 seconds of silence + 1 second of speech + 1 second of silence
    audio = np.zeros(16000 * 5, dtype=np.float32)
    audio[16000 * 3:16000 * 4] = 0.25

    t = engine.transcribe(audio, fast=False, language="en", vad_filter=False)
    assert t.text == "IIIT Naya Raipur fees"
    assert t.detected_language == "en"
    assert len(captured_calls) == 1
    trimmed_len, kwargs = captured_calls[0]
    assert kwargs["language"] == "en"
    assert kwargs["beam_size"] == 1
    assert kwargs["vad_filter"] is False
    assert "vad_parameters" not in kwargs
    # Fast numpy edge trim should shorten the 5s buffer to ~1.7s (1s speech + 0.35s pad each side)
    assert trimmed_len < len(audio)


def test_faster_whisper_no_duplicate_retry_when_vad_already_false():
    calls = 0

    class _EmptyWhisperModel:
        def transcribe(self, audio, **kwargs):
            nonlocal calls
            calls += 1
            return [], SimpleNamespace(language="en")

    engine = asr_mod.FasterWhisperEngine.__new__(asr_mod.FasterWhisperEngine)
    engine._model = _EmptyWhisperModel()

    audio = np.full(16000, 0.2, dtype=np.float32)
    t = engine.transcribe(audio, fast=False, language="en", vad_filter=False)
    assert t.text == ""
    assert calls == 1


def test_preload_engines_loads_and_warms_whisper_and_mms(monkeypatch):
    events = []

    class _StubWhisper:
        def warmup(self):
            events.append("whisper.warmup")

    class _StubMMS:
        def warmup(self):
            events.append("mms.warmup")

    def _fake_get_engine(language="auto"):
        events.append(f"get_engine({language})")
        return _StubMMS() if language == "hne" else _StubWhisper()

    monkeypatch.setattr(asr_mod, "get_engine", _fake_get_engine)
    res = asr_mod.preload_engines(preload_mms=True, warmup=True)
    assert res == {"whisper": True, "mms": True}
    assert events == [
        "get_engine(auto)",
        "whisper.warmup",
        "get_engine(hne)",
        "mms.warmup",
    ]
