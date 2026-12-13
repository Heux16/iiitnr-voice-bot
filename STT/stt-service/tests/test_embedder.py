"""Unit tests for STT EOS latency defaults and local E5 embedder prefixing."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import settings
from src.embedder import _apply_e5_prefix


def test_eos_silence_defaults_reduced_for_low_latency():
    assert settings.END_OF_SPEECH_SILENCE_MS == 850
    assert settings.EOU_MAX_SILENCE_MS == 850
    assert settings.EOU_MIN_SILENCE_MS == 300


def test_embedder_cpu_int8_defaults():
    assert settings.EMBED_MODEL_NAME == "BAAI/bge-m3"
    assert settings.EMBED_DEVICE == "cpu"
    assert settings.EMBED_CPU_INT8 is True
    assert settings.EMBED_CPU_THREADS == 6
    assert settings.EMBED_QUERY_MAX_LENGTH == 128


def test_e5_prefix_applies_query_and_passage_instructions():
    assert _apply_e5_prefix("What is the hostel fee?", "query") == "query: What is the hostel fee?"
    assert _apply_e5_prefix("Hostel fee is 15000", "RETRIEVAL_DOCUMENT") == "passage: Hostel fee is 15000"
    assert _apply_e5_prefix("Hostel fee is 15000", "passage") == "passage: Hostel fee is 15000"
    assert _apply_e5_prefix("query: already prefixed", "query") == "query: already prefixed"
    assert _apply_e5_prefix("passage: already prefixed", "passage") == "passage: already prefixed"
