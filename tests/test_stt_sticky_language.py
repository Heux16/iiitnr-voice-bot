"""Tests for sticky session STT language resolution."""
from app.prompt_builder import resolve_stt_language


def test_turn1_auto_stays_auto_even_after_default_greeting():
    # Voice call greeting sets active_conversation_language="hindi" before user speaks Turn 1.
    # On Turn 1 (has_completed_user_turn=False) with no lock, STT must stay "auto".
    assert (
        resolve_stt_language(
            selected_stt_lang="auto",
            assistant_language_lock="auto",
            active_conversation_language="hindi",
            has_completed_user_turn=False,
        )
        == "auto"
    )


def test_turn2_uses_sticky_session_language():
    assert (
        resolve_stt_language(
            selected_stt_lang="auto",
            assistant_language_lock="auto",
            active_conversation_language="english",
            has_completed_user_turn=True,
        )
        == "en"
    )
    assert (
        resolve_stt_language(
            selected_stt_lang="auto",
            assistant_language_lock="auto",
            active_conversation_language="hindi",
            has_completed_user_turn=True,
        )
        == "hi"
    )
    assert (
        resolve_stt_language(
            selected_stt_lang="auto",
            assistant_language_lock="auto",
            active_conversation_language="chhattisgarhi",
            has_completed_user_turn=True,
        )
        == "hne"
    )


def test_assistant_language_lock_applies_on_turn1():
    assert (
        resolve_stt_language(
            selected_stt_lang="auto",
            assistant_language_lock="english",
            active_conversation_language=None,
            has_completed_user_turn=False,
        )
        == "en"
    )
    assert (
        resolve_stt_language(
            selected_stt_lang="auto",
            assistant_language_lock="hindi",
            active_conversation_language=None,
            has_completed_user_turn=False,
        )
        == "hi"
    )
    assert (
        resolve_stt_language(
            selected_stt_lang="auto",
            assistant_language_lock="chhattisgarhi",
            active_conversation_language=None,
            has_completed_user_turn=False,
        )
        == "hne"
    )


def test_explicit_voice_dropdown_overrides_lock_and_sticky():
    assert (
        resolve_stt_language(
            selected_stt_lang="hne",
            assistant_language_lock="english",
            active_conversation_language="english",
            has_completed_user_turn=True,
        )
        == "hne"
    )
