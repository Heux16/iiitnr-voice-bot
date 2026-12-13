"""
Central configuration for the Windows Phone Link + virtual-cable phone bridge.

Defaults match the Phase 0 verified setup on this laptop:
  * Caller -> Laptop : WASAPI loopback on "Speakers" (Realtek Audio, 48 kHz)
  * Laptop -> Caller : "CABLE Input" (VB-Audio Virtual Cable, 48 kHz -> Phone Link mic "CABLE Output")
  * Greeting         : Hindi, Female voice
  * Max call length  : 5 minutes (300 s)

Override via CLI flags in `phone_bridge.run_bridge` or `PHONE_BRIDGE_*` env vars.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class BridgeConfig:
    # --- Audio routing ---
    # Set `input_use_loopback=True` for Mode B (1 free VB-CABLE + WASAPI loopback on Phone Link speaker).
    # Set `input_use_loopback=False` for Mode A (2 VB-CABLEs; `input_device="CABLE Output"`).
    input_device: str = os.getenv("PHONE_BRIDGE_IN_DEVICE", "Speakers")
    input_use_loopback: bool = _env_bool("PHONE_BRIDGE_IN_LOOPBACK", True)
    output_device: str = os.getenv("PHONE_BRIDGE_OUT_DEVICE", "CABLE Input")

    # STT service audio format (must match STT/stt-service/src/config.py)
    stt_sample_rate: int = 16000
    stt_frame_samples: int = 512  # 32 ms @ 16 kHz (Silero VAD frame size)
    input_gain: float = float(os.getenv("PHONE_BRIDGE_INPUT_GAIN", "1.0"))
    output_gain: float = float(os.getenv("PHONE_BRIDGE_OUTPUT_GAIN", "0.9"))

    # --- Microservices ---
    stt_ws_url: str = os.getenv("PHONE_BRIDGE_STT_WS", "ws://127.0.0.1:8001/ws/stt")
    stt_health_url: str = os.getenv("PHONE_BRIDGE_STT_HEALTH", "http://127.0.0.1:8001/health")
    stt_api_key: str = os.getenv("STT_API_KEY", "")
    tts_url: str = os.getenv("PHONE_BRIDGE_TTS_URL", "http://127.0.0.1:8000")
    tts_voice: str = os.getenv("PHONE_BRIDGE_TTS_VOICE", "Female")
    tts_timeout_s: float = 25.0

    # --- Phone Link UI Automation ---
    auto_accept: bool = _env_bool("PHONE_BRIDGE_AUTO_ACCEPT", True)
    auto_accept_delay_s: float = float(os.getenv("PHONE_BRIDGE_ACCEPT_DELAY_S", "1.5"))
    auto_hangup: bool = _env_bool("PHONE_BRIDGE_AUTO_HANGUP", True)
    detector_poll_s: float = 0.35

    # --- Conversation behaviour ---
    default_language: str = "hindi"
    # Lock both STT language (skipping Whisper auto-detect) and reply language after Turn 1
    lock_language_after_turn1: bool = _env_bool("PHONE_BRIDGE_LOCK_LANG_AFTER_TURN1", True)
    # Ignore empty/garbled STT hallucinations (e.g. conf=0.0) and avoid locking language on weak turns
    min_stt_confidence: float = float(os.getenv("PHONE_BRIDGE_MIN_STT_CONFIDENCE", "0.15"))
    min_lock_confidence: float = float(os.getenv("PHONE_BRIDGE_MIN_LOCK_CONFIDENCE", "0.40"))
    low_conf_unlock_streak: int = int(os.getenv("PHONE_BRIDGE_LOW_CONF_UNLOCK_STREAK", "2"))
    barge_in_enabled: bool = _env_bool("PHONE_BRIDGE_BARGE_IN", False)
    # Never let clicks/echo interrupt the opening greeting
    barge_in_during_greeting: bool = _env_bool("PHONE_BRIDGE_GREETING_BARGE_IN", False)
    # Ignore speech_started during the first N ms after an answer starts playing
    barge_in_grace_ms: int = 650
    # After playback finishes, ignore stale STT events for a brief moment
    post_playback_guard_ms: int = 200
    # 0.0 = play a natural acknowledgement filler immediately as soon as caller finishes speaking
    filler_delay_s: float = float(os.getenv("PHONE_BRIDGE_FILLER_DELAY_S", "0.0"))
    # Re-prompt caller if silent for this many seconds while listening
    reprompt_silence_s: float = 10.0
    max_reprompts: int = 2
    max_call_duration_s: float = 300.0  # 5 minutes

    # --- Spoken fixed phrases (pre-synthesised at startup for 0 ms latency) ---
    greeting_text: str = (
        "नमस्ते! आप आई आई आई टी नया रायपुर के ए आई सहायक से बात कर रहे हैं। "
        "आप हिंदी, छत्तीसगढ़ी या इंग्लिश में अपना सवाल पूछ सकते हैं।"
    )
    filler_text: str = "जी, एक सेकंड रुकिए, मैं देखती हूँ।"
    filler_phrases_hindi: tuple[str, ...] = (
        "जी, एक सेकंड रुकिए, मैं देखती हूँ।",
        "बिल्कुल, अभी बताती हूँ।",
        "जी हाँ, ज़रा एक पल रुकिए।",
        "ठीक है, मैं अभी जानकारी निकाल रही हूँ।",
        "अच्छा सवाल है, बस एक सेकंड।",
        "जी, मैं तुरंत चेक कर रही हूँ।",
    )
    filler_phrases_english: tuple[str, ...] = (
        "Sure, just a second, let me check that for you.",
        "Of course, give me just a moment.",
        "Let me quickly look that up for you.",
    )
    filler_phrases_chhattisgarhi: tuple[str, ...] = (
        "जी, बस एक सेकंड रुकहू, मैं देखत हंव।",
        "हव जी, अभी जानकारी बतावत हंव।",
    )
    quick_hello_reply_hindi: str = "जी नमस्ते, मैं सुन रही हूँ। बताइए आपका क्या सवाल है?"
    quick_hello_reply_english: str = "Hello! I am listening. How can I help you with IIIT Naya Raipur?"
    quick_hello_reply_chhattisgarhi: str = "जय जोहार! मैं सुनत हंव। बताव आपमन के का सवाल हे?"
    lang_switch_reply_hindi: str = "जी बिल्कुल, अब मैं हिंदी में बात करूँगी। बताइए आपका क्या सवाल है?"
    lang_switch_reply_english: str = "Sure, I will speak in English from now on. How can I help you?"
    lang_switch_reply_chhattisgarhi: str = "जय जोहार! बिल्कुल, अब मैं छत्तीसगढ़ी म बात करहूँ। बताव आपमन के का सवाल हे?"
    low_conf_retry_hindi: str = "माफ़ कीजिए, आपकी आवाज़ साफ़ नहीं आई। कृपया दोबारा बोलिए।"
    low_conf_retry_english: str = "Sorry, I did not catch that clearly. Could you please repeat?"
    low_conf_retry_chhattisgarhi: str = "मोला माफ करहू, आपमन के आवाज साफ नइ आइस। कृपा करके फेर ले बोलहू।"
    auto_escalate_refusal_streak: int = int(os.getenv("PHONE_BRIDGE_AUTO_ESCALATE_REFUSALS", "2"))
    escalation_reply_hindi: str = (
        "जी बिल्कुल, मैंने आपका अनुरोध हमारे शैक्षणिक कार्यालय के लिए दर्ज कर लिया है। "
        "आप कार्यदिवसों में शून्य सात सात एक, दो चार सात, चार एक आठ दो पर भी संपर्क कर सकते हैं।"
    )
    escalation_reply_english: str = (
        "Sure, I have logged a callback request for you with the IIIT Naya Raipur Academic Office. "
        "You can also reach our helpline at zero seven seven one, two four seven, four one eight two on working days."
    )
    escalation_reply_chhattisgarhi: str = (
        "हव जी, मैं आपमन के कॉल बैक अनुरोध ला शैक्षणिक कार्यालय बर दर्ज कर ले हंव। "
        "आपमन काम के दिन म शून्य सात सात एक, दो चार सात, चार एक आठ दो म भी संपर्क कर सकथो।"
    )
    reprompt_text: str = "क्या आप सुन पा रहे हैं? कृपया अपना सवाल पूछिए।"
    goodbye_text: str = "धन्यवाद! आई आई आई टी नया रायपुर में कॉल करने के लिए शुक्रिया। नमस्ते!"
    max_duration_text: str = (
        "हमारी कॉल का समय पूरा हो गया है। अधिक जानकारी के लिए कृपया फिर से कॉल करें। धन्यवाद, नमस्ते!"
    )
    error_text: str = "माफ़ कीजिए, थोड़ी तकनीकी दिक्कत आ गई। कृपया अपना सवाल दोबारा पूछिए।"

    # --- Logging & debug ---
    log_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "logs" / "phone_calls")
    helpdesk_db_path: Path | None = None
    record_calls_wav: bool = _env_bool("PHONE_BRIDGE_RECORD_WAV", True)

    def __post_init__(self) -> None:
        if self.helpdesk_db_path is None:
            default_log_dir = PROJECT_ROOT / "logs" / "phone_calls"
            if self.log_dir == default_log_dir:
                self.helpdesk_db_path = PROJECT_ROOT / "logs" / "helpdesk.db"
            else:
                self.helpdesk_db_path = self.log_dir / "helpdesk.db"
