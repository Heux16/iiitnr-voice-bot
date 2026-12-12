"""
ASR engine abstraction with Multilingual Whisper and Chhattisgarhi MMS support.

- FasterWhisperEngine: multilingual Whisper (English, Hindi, Hinglish, auto-detection)
- ChhattisgarhiMMSEngine: Meta MMS (facebook/mms-1b-all) with 'hne' adapter
"""
from __future__ import annotations

import logging
import os
import sys
import time
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import torch

LOGGER = logging.getLogger("stt-asr")

# Ensure CUDA runtime libraries from torch are discoverable by CTranslate2 on Windows
if sys.platform == "win32":
    torch_lib = os.path.join(sys.prefix, "Lib", "site-packages", "torch", "lib")
    if os.path.exists(torch_lib):
        try:
            os.add_dll_directory(torch_lib)
        except Exception:
            pass
        if torch_lib not in os.environ.get("PATH", ""):
            os.environ["PATH"] = torch_lib + os.pathsep + os.environ.get("PATH", "")

from faster_whisper import WhisperModel
from src.config import settings

# Phrases Whisper hallucinates when given silence or quiet background noise
SILENCE_HALLUCINATIONS = {
    "thank you", "thank you.", "thank you for watching", "thank you for watching.",
    "thanks for watching", "thanks for watching.", "subtitles by", "bye", "bye.", "you",
    "thank you very much.", "thank you very much", "watching", "watching."
}


@dataclass
class Transcript:
    text: str
    avg_logprob: float  # confidence proxy in [-1, 0]
    no_speech_prob: float  # probability segment was not speech (0-1)
    inference_ms: float
    detected_language: str = ""


class ASREngine(ABC):
    @abstractmethod
    def transcribe(
        self,
        audio: np.ndarray,
        *,
        fast: bool,
        language: str | None = None,
        vad_filter: bool | None = None,
    ) -> Transcript:
        """
        audio: float32 mono PCM at settings.SAMPLE_RATE, values in [-1, 1]
        fast:  True for partial transcripts (greedy), False for final transcripts
        language: Optional language code ('auto', 'hne', 'hi', 'en')
        vad_filter: Optional override for server-side Silero VAD (False skips redundant VAD when client trimmed silence)
        """
        raise NotImplementedError

    def warmup(self) -> None:
        """Optional dummy forward pass to pre-compile CUDA kernels at startup."""
        return None


def _trim_silence(audio: np.ndarray, threshold: float = 0.01, pad_sec: float = 0.35) -> np.ndarray:
    """Fast NumPy leading/trailing silence trim with generous padding (<0.2ms)."""
    if len(audio) == 0:
        return audio
    speech_indices = np.where(np.abs(audio) > threshold)[0]
    if len(speech_indices) == 0:
        return audio
    pad = int(settings.SAMPLE_RATE * pad_sec)
    start = max(0, int(speech_indices[0]) - pad)
    end = min(len(audio), int(speech_indices[-1]) + pad)
    return np.ascontiguousarray(audio[start:end], dtype=np.float32)


def normalize_spoken_acronyms(text: str) -> str:
    """
    Normalise common phonetic misrecognitions of institute acronyms
    when spoken in Indian English, Hindi, or Chhattisgarhi.
    """
    if not text:
        return text

    # Phonetic variations of "Triple IT / Triple I T" in Devanagari or English
    text = re.sub(
        r"(?:प्रिबल|ट्रिपल|ट्रिपिल|त्रिपल|Triple)\s*(?:I\s*I\s*T|I\s*T|आई\s*आई\s*टी|आई\s*टी|eye\s*tea|I\.T\.)",
        "IIIT",
        text,
        flags=re.IGNORECASE,
    )
    # Devanagari expansion
    text = re.sub(r"आई\s*आई\s*आई\s*टी", "IIIT", text)
    # Common Devanagari phonetic misspelling for location query
    text = re.sub(r"\bइस्थित\b", "स्थित", text)
    return re.sub(r"\s+", " ", text).strip()


class FasterWhisperEngine(ASREngine):
    """
    Multilingual Whisper engine (CTranslate2).
    Capable of automatic language detection, fluent Hindi, English, and Hinglish.
    """
    def __init__(self):
        device = settings.ASR_DEVICE
        compute_type = settings.ASR_COMPUTE_TYPE
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
            compute_type = "int8"

        try:
            self._model = WhisperModel(
                settings.ASR_MODEL_SIZE,
                device=device,
                compute_type=compute_type,
                local_files_only=settings.ASR_LOCAL_FILES_ONLY,
            )
        except Exception as e:
            if settings.ASR_LOCAL_FILES_ONLY:
                LOGGER.warning(
                    "Whisper local_files_only=True failed (%s); falling back to online download",
                    e,
                )
                self._model = WhisperModel(
                    settings.ASR_MODEL_SIZE,
                    device=device,
                    compute_type=compute_type,
                    local_files_only=False,
                )
            else:
                raise

    def warmup(self) -> None:
        """Compile CTranslate2/CUDA kernels on a tiny dummy clip at startup."""
        t0 = time.monotonic()
        dummy = np.zeros(int(settings.SAMPLE_RATE * 0.5), dtype=np.float32)
        try:
            segs, _ = self._model.transcribe(
                dummy,
                language="en",
                beam_size=1,
                temperature=0.0,
                vad_filter=False,
                condition_on_previous_text=False,
                word_timestamps=False,
            )
            list(segs)
            LOGGER.info("Whisper warmup complete in %.0f ms", (time.monotonic() - t0) * 1000)
        except Exception as e:
            LOGGER.warning("Whisper warmup skipped: %s", e)

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        fast: bool,
        language: str | None = None,
        vad_filter: bool | None = None,
    ) -> Transcript:
        t0 = time.monotonic()
        audio = np.ascontiguousarray(audio, dtype=np.float32)

        target_lang = None
        req_lang = (language or settings.ASR_LANGUAGE).lower()
        if req_lang not in ("auto", "none", "hne", ""):
            target_lang = req_lang

        # Domain guidance: language-specific prompts avoid cross-language confusion
        prompt = None
        hotwords = (
            "IIIT IIIT-NR Triple IT Triple I T ट्रिपल आईटी ट्रिपल आई टी आईआईआईटी "
            "Naya Raipur नया रायपुर B.Tech M.Tech CSE DSAI ECE admissions fees hostel "
            "cutoff स्थित सीजीपीए बीटेक एमटेक फीस"
        )
        if target_lang == "hi":
            prompt = "आईआईआईटी नया रायपुर, ट्रिपल आईटी, बीटेक, एमटेक, फीस, प्रवेश, हॉस्टल, छात्रवृत्ति, स्थित, सीजीपीए."
        elif target_lang == "en":
            prompt = "IIIT Naya Raipur, Dr. SPM IIIT-NR, Triple IT, B.Tech, M.Tech, Ph.D., admissions, fees, hostel, courses, CGPA."
        else:
            prompt = "IIIT Naya Raipur, ट्रिपल आई टी नया रायपुर, B.Tech, M.Tech, CSE, DSAI, ECE, फीस, स्थित, admissions, hostel."

        beam = settings.ASR_BEAM_SIZE if fast else settings.ASR_FINAL_BEAM_SIZE
        use_vad = (False if fast else settings.ASR_VAD_FILTER) if vad_filter is None else vad_filter

        # When client VAD already trimmed silence (use_vad=False), apply a sub-millisecond
        # amplitude edge trim instead of running redundant server-side Silero ONNX VAD.
        decode_audio = audio if use_vad else _trim_silence(audio, threshold=0.01, pad_sec=0.35)

        transcribe_kwargs = dict(
            language=target_lang,
            beam_size=beam,
            temperature=0.0 if fast else [0.0, 0.2],  # Cap fallback to 0.2: eliminates 25s multi-temp hangs
            vad_filter=use_vad,
            condition_on_previous_text=False,
            word_timestamps=False,
            initial_prompt=prompt,
            hotwords=hotwords,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
        )
        if use_vad:
            transcribe_kwargs["vad_parameters"] = dict(
                threshold=0.18,
                min_silence_duration_ms=1200,
                speech_pad_ms=400,
            )

        # 1. Primary decode
        try:
            segments, info = self._model.transcribe(decode_audio, **transcribe_kwargs)
            segments = list(segments)
        except Exception as e:
            LOGGER.warning("Whisper transcription exception: %s", e)
            segments, info = [], None

        # 2. Fallback: only if server-side VAD returned nothing on non-silent audio, retry without VAD
        if use_vad and not segments and np.max(np.abs(audio)) > 0.02:
            LOGGER.info("VAD returned 0 segments on non-silent audio; retrying without VAD filter")
            try:
                segments, info = self._model.transcribe(
                    _trim_silence(audio, threshold=0.01, pad_sec=0.35),
                    language=target_lang,
                    beam_size=1,
                    temperature=0.0,
                    vad_filter=False,
                    condition_on_previous_text=False,
                    word_timestamps=False,
                    initial_prompt=prompt,
                    hotwords=hotwords,
                    repetition_penalty=1.15,
                    no_repeat_ngram_size=3,
                )
                segments = list(segments)
            except Exception as e:
                LOGGER.warning("Whisper fallback exception: %s", e)
                segments, info = [], None

        text = " ".join(s.text.strip() for s in segments).strip()
        avg_logprob = sum(s.avg_logprob for s in segments) / len(segments) if segments else -1.0
        no_speech_prob = max((s.no_speech_prob for s in segments), default=1.0)
        detected_lang = getattr(info, "language", target_lang or "unknown") if info else (target_lang or "unknown")

        # Map related Indic language misdetections (common with Indian English/Hindi accent) to Hindi
        if detected_lang in ("mr", "ne", "ur", "sa", "pa", "gu", "bn", "ta", "te", "kn", "ml") or re.search(r"[\u0900-\u097F]", text):
            detected_lang = "hi"
        elif target_lang is None and detected_lang not in ("en", "hi", "hne"):
            detected_lang = "en"

        # Discard only known silence hallucination phrases (never discard real speech words)
        clean = text.strip().lower().rstrip(".!,?")
        if clean in SILENCE_HALLUCINATIONS:
            LOGGER.info("Discarded known silence hallucination phrase: %r", text)
            text = ""

        # Normalise spoken acronyms (e.g. "Triple IT" / "प्रिबल IIT" -> "IIIT")
        text = normalize_spoken_acronyms(text)

        return Transcript(
            text=text,
            avg_logprob=avg_logprob,
            no_speech_prob=no_speech_prob,
            inference_ms=(time.monotonic() - t0) * 1000,
            detected_language=detected_lang,
        )


def clean_mms_devanagari(text: str) -> str:
    """
    MMS's CTC output can insert stray spaces before Devanagari matras/vowel signs on
    lower-resource adapters, which detaches them from their base consonant and renders as a
    dotted circle (◌). This rejoins them.
    """
    if not text:
        return ""
    text = re.sub(r'\s+([\u093e-\u094c\u0901-\u0903\u094d])', r'\1', text)
    text = normalize_spoken_acronyms(text)
    return re.sub(r'\s+', ' ', text).strip()


class ChhattisgarhiMMSEngine(ASREngine):
    """
    Meta MMS (facebook/mms-1b-all) for Chhattisgarhi ('hne').
    Uses Wav2Vec2 CTC with language adapter 'hne'.
    """
    def __init__(self, local_files_only: bool | None = None):
        from transformers import Wav2Vec2ForCTC, AutoProcessor
        model_id = "facebook/mms-1b-all"
        self._device = "cuda" if (settings.ASR_DEVICE == "cuda" and torch.cuda.is_available()) else "cpu"
        if settings.MMS_DTYPE not in {"float32", "float16", "bfloat16"}:
            raise ValueError("STT_MMS_DTYPE must be float32, float16, or bfloat16")
        self._dtype = getattr(torch, settings.MMS_DTYPE) if self._device == "cuda" else torch.float32

        use_local = settings.MMS_LOCAL_FILES_ONLY if local_files_only is None else local_files_only
        t0 = time.monotonic()
        try:
            self._processor = AutoProcessor.from_pretrained(model_id, local_files_only=use_local)
            self._model = Wav2Vec2ForCTC.from_pretrained(
                model_id,
                torch_dtype=self._dtype,
                local_files_only=use_local,
            )
            self._processor.tokenizer.set_target_lang("hne")
            self._model.load_adapter("hne", local_files_only=use_local)
        except Exception as e:
            if use_local:
                LOGGER.warning(
                    "MMS local_files_only=True failed (%s); falling back to online HuggingFace fetch",
                    e,
                )
                self._processor = AutoProcessor.from_pretrained(model_id, local_files_only=False)
                self._model = Wav2Vec2ForCTC.from_pretrained(
                    model_id,
                    torch_dtype=self._dtype,
                    local_files_only=False,
                )
                self._processor.tokenizer.set_target_lang("hne")
                self._model.load_adapter("hne", local_files_only=False)
            else:
                raise
        self._model.to(self._device).eval()
        LOGGER.info(
            "ChhattisgarhiMMSEngine loaded on %s (%s, local_files_only=%s) in %.0f ms",
            self._device,
            self._dtype,
            use_local,
            (time.monotonic() - t0) * 1000,
        )

    def warmup(self) -> None:
        """Run a short dummy forward pass so CUDA kernels compile before Turn 1."""
        t0 = time.monotonic()
        dummy = np.full(int(settings.SAMPLE_RATE * 0.5), 0.02, dtype=np.float32)
        try:
            inputs = self._processor(dummy, sampling_rate=settings.SAMPLE_RATE, return_tensors="pt")
            inputs = {
                k: v.to(device=self._device, dtype=self._dtype) if v.is_floating_point()
                else v.to(self._device) for k, v in inputs.items()
            }
            with torch.inference_mode():
                _ = self._model(**inputs).logits
            LOGGER.info("MMS warmup complete in %.0f ms", (time.monotonic() - t0) * 1000)
        except Exception as e:
            LOGGER.warning("MMS warmup skipped: %s", e)

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        fast: bool,
        language: str | None = None,
        vad_filter: bool | None = None,
    ) -> Transcript:
        t0 = time.monotonic()
        audio = np.ascontiguousarray(audio, dtype=np.float32)

        # Trim leading/trailing silence with generous padding so soft consonants aren't lost
        audio = _trim_silence(audio, threshold=0.01, pad_sec=0.40)

        if len(audio) < int(settings.SAMPLE_RATE * 0.2):
            return Transcript(text="", avg_logprob=0.0, no_speech_prob=1.0, inference_ms=0.0, detected_language="hne")

        inputs = self._processor(audio, sampling_rate=settings.SAMPLE_RATE, return_tensors="pt")
        inputs = {
            k: v.to(device=self._device, dtype=self._dtype) if v.is_floating_point()
            else v.to(self._device) for k, v in inputs.items()
        }
        with torch.inference_mode():
            logits = self._model(**inputs).logits
        ids = torch.argmax(logits, dim=-1)[0]
        text = clean_mms_devanagari(self._processor.decode(ids).strip())
        return Transcript(
            text=text,
            avg_logprob=0.0,
            no_speech_prob=0.0 if text else 1.0,
            inference_ms=(time.monotonic() - t0) * 1000,
            detected_language="hne",
        )


_WHISPER_SINGLETON: FasterWhisperEngine | None = None
_MMS_SINGLETON: ChhattisgarhiMMSEngine | None = None


def is_mms_loaded() -> bool:
    """Return True when the Chhattisgarhi MMS singleton is already loaded in memory."""
    return _MMS_SINGLETON is not None


def preload_engines(*, preload_mms: bool | None = None, warmup: bool = True) -> dict[str, bool]:
    """Preload ASR singletons during server startup to eliminate first-turn cold-load freezes."""
    status = {"whisper": False, "mms": False}

    whisper_engine = get_engine("auto")
    if warmup:
        whisper_engine.warmup()
    status["whisper"] = True

    should_preload_mms = settings.PRELOAD_MMS if preload_mms is None else preload_mms
    if should_preload_mms:
        try:
            mms_engine = get_engine("hne")
            if warmup:
                mms_engine.warmup()
            status["mms"] = True
        except Exception as e:
            LOGGER.warning("Failed to preload ChhattisgarhiMMSEngine at startup (will lazy-load on demand): %s", e)

    return status


def get_engine(language: str = "auto") -> ASREngine:
    """
    Returns the appropriate engine singleton for the requested language:
    - 'hne': ChhattisgarhiMMSEngine
    - 'auto', 'hi', 'en', etc.: FasterWhisperEngine
    """
    global _WHISPER_SINGLETON, _MMS_SINGLETON
    lang = (language or settings.ASR_LANGUAGE).lower()

    if lang == "hne":
        if _MMS_SINGLETON is None:
            _MMS_SINGLETON = ChhattisgarhiMMSEngine(local_files_only=settings.MMS_LOCAL_FILES_ONLY)
        return _MMS_SINGLETON
    else:
        if _WHISPER_SINGLETON is None:
            _WHISPER_SINGLETON = FasterWhisperEngine()
        return _WHISPER_SINGLETON


def logprob_to_confidence(avg_logprob: float) -> float:
    """Rough mapping of avg_logprob -> a 0..1 'confidence'."""
    return max(0.0, min(1.0, 1.0 + avg_logprob))


_CHHATTISGARHI_STRONG_WORDS = frozenset({
    "कतेक", "काबर", "कइसे", "कइसन", "कइसने", "किसन", "कती", "कनहा", "कोनसे", "कोनहा",
    "ओखर", "ओखरे", "एखर", "एखरे", "ओमन", "ओमनला", "ओमनके", "एमन", "एमनला", "एमनके",
    "मोर", "मोला", "हमर", "हमार", "तोर", "तोला", "तुहार", "तोहर", "ओला", "एला",
    "अउ", "अऊ", "कोती", "बर",
    "हावे", "हावै", "हवय", "हवै", "लगही", "लागही", "मिलही", "जाही", "आही", "होही", "करही",
    "रहिथे", "रहिथें", "रहिथन", "पड़ही", "सकही", "नोहे", "नइ", "नइये", "नइखे",
    "आंव", "हंव", "हंस", "बताव", "बतावा", "बताहू", "करहू", "देखहू",
    "करबो", "जाबो", "आबो", "देखबो", "बताबो",
    "जोहार", "संगवारी", "संगवारीमन", "संगी", "ददा", "दाई", "बछर", "रुपिया",
    "छत्तीसगढ़ी", "छत्तीसगढी", "छतीसगढ़ी", "छतीसगढी",
})

_CHHATTISGARHI_WEAK_WORDS = frozenset({
    "म", "मा", "हे", "ला", "ले", "सन", "हव", "आय", "आये", "कोन", "गा",
})

_CHHATTISGARHI_SUFFIX_EXCLUSIONS = frozenset({
    "ऑफिस", "आफिस", "फीस", "नोटिस", "पुलिस", "प्रैक्टिस", "सर्विस", "मिस", "लिस्ट", "ब्रिटिश",
})

_CHHATTISGARHI_STRONG_SUFFIXES = (
    re.compile(r"[\u0900-\u097F]{2,}(?:हू|बो|हिस|थन|थव|थस|मनला|मनके)$"),
    re.compile(r"[\u0900-\u097F]{3,}(?:िस|इस)$"),
)

_CHHATTISGARHI_ROMAN_WORDS = frozenset({
    "katek", "kabar", "kaabar", "kaisan", "kisan", "hawe", "heve", "haway", "hawai",
    "laghi", "laaghi", "milhi", "jaahi", "aahi", "hohi", "karhi", "rahithe", "rahithan",
    "okhar", "ekhar", "oman", "eman", "aau", "sangwari", "sangi", "johar",
    "bataw", "batawa", "karhu", "dekhhu", "karbo", "jaabo",
    "chhattisgarhi", "chhatisgarhi", "chattisgarhi",
})


def chhattisgarhi_dialect_score(text: str) -> float:
    """Score Chhattisgarhi dialect strength without false-triggering on single CTC drops."""
    if not text:
        return 0.0
    tokens = [t.lower() for t in re.findall(r"[\u0900-\u097F]+|[a-zA-Z]+", text)]
    if not tokens:
        return 0.0

    score = 0.0
    has_multiple_tokens = len(tokens) >= 2
    for tok in dict.fromkeys(tokens):
        if tok in _CHHATTISGARHI_STRONG_WORDS or tok in _CHHATTISGARHI_ROMAN_WORDS:
            score += 2.0
        elif tok not in _CHHATTISGARHI_SUFFIX_EXCLUSIONS and any(
            pat.search(tok) for pat in _CHHATTISGARHI_STRONG_SUFFIXES
        ):
            score += 2.0
        elif has_multiple_tokens and tok in _CHHATTISGARHI_WEAK_WORDS:
            score += 0.5
    return score


def is_chhattisgarhi_text(text: str, min_score: float = 2.0) -> bool:
    """Return True when text meets the minimum Chhattisgarhi dialect score."""
    return chhattisgarhi_dialect_score(text) >= min_score


def transcribe_auto_with_mms_fallback(
    audio: np.ndarray,
    *,
    whisper_engine: ASREngine,
    mms_engine: ASREngine | None = None,
    fast: bool = False,
    vad_filter: bool | None = None,
    mms_conf_threshold: float | None = None,
) -> Transcript:
    """Transcribe in auto mode, probing preloaded Chhattisgarhi MMS when Whisper is uncertain or Indic."""
    try:
        whisper_res = whisper_engine.transcribe(
            audio, fast=fast, language="auto", vad_filter=vad_filter
        )
    except TypeError:
        try:
            whisper_res = whisper_engine.transcribe(audio, fast=fast, language="auto")
        except TypeError:
            whisper_res = whisper_engine.transcribe(audio, fast=fast)

    if (
        fast
        or not settings.AUTO_DETECT_CHHATTISGARHI
        or len(audio) < int(settings.SAMPLE_RATE * 0.2)
        or float(np.max(np.abs(audio))) < 0.02
    ):
        return whisper_res

    conf = logprob_to_confidence(whisper_res.avg_logprob)
    thresh = (
        settings.AUTO_MMS_CONFIDENCE_THRESHOLD
        if mms_conf_threshold is None
        else mms_conf_threshold
    )
    has_devanagari = bool(re.search(r"[\u0900-\u097F]", whisper_res.text or ""))
    whisper_cg_score = chhattisgarhi_dialect_score(whisper_res.text)
    should_probe_mms = (
        (conf < thresh)
        or has_devanagari
        or (whisper_res.detected_language == "hi")
        or (not whisper_res.text)
        or (whisper_cg_score >= 2.0)
    )
    if not should_probe_mms:
        return whisper_res

    if (
        whisper_res.no_speech_prob >= settings.NO_SPEECH_PROB_THRESHOLD
        and not whisper_res.text
        and len(_trim_silence(audio, threshold=0.01, pad_sec=0.0)) < int(settings.SAMPLE_RATE * 0.35)
    ):
        return whisper_res

    mms = mms_engine
    if mms is None and is_mms_loaded():
        mms = get_engine("hne")
    if mms is None:
        if whisper_cg_score >= 2.0:
            return Transcript(
                text=whisper_res.text,
                avg_logprob=whisper_res.avg_logprob,
                no_speech_prob=whisper_res.no_speech_prob,
                inference_ms=whisper_res.inference_ms,
                detected_language="hne",
            )
        return whisper_res

    try:
        try:
            mms_res = mms.transcribe(audio, fast=False, language="hne")
        except TypeError:
            mms_res = mms.transcribe(audio, fast=False)
    except Exception as exc:
        LOGGER.warning("MMS auto-detect fallback failed: %s", exc)
        return whisper_res

    mms_cg_score = chhattisgarhi_dialect_score(mms_res.text)
    mms_words = re.findall(r"[\u0900-\u097F]+", mms_res.text or "")
    if whisper_res.no_speech_prob >= settings.NO_SPEECH_PROB_THRESHOLD and not whisper_res.text:
        mms_wins = mms_cg_score >= 2.0 and len(mms_words) >= 2
    else:
        mms_wins = (
            (mms_cg_score >= 2.0 and len(mms_words) >= 1)
            or (whisper_cg_score >= 2.0 and len(mms_words) >= 1)
            or (conf < thresh and mms_cg_score >= 1.5 and len(mms_words) >= 2)
        )

    total_ms = whisper_res.inference_ms + mms_res.inference_ms
    if mms_wins:
        LOGGER.info(
            "Auto-detect selected Chhattisgarhi MMS: whisper=(%r, lang=%s, conf=%.2f, cg=%.1f) "
            "mms=(%r, cg=%.1f, total=%.0fms)",
            whisper_res.text,
            whisper_res.detected_language,
            conf,
            whisper_cg_score,
            mms_res.text,
            mms_cg_score,
            total_ms,
        )
        return Transcript(
            text=mms_res.text,
            avg_logprob=-0.10,
            no_speech_prob=0.0,
            inference_ms=total_ms,
            detected_language="hne",
        )

    if whisper_cg_score >= 2.0:
        return Transcript(
            text=whisper_res.text,
            avg_logprob=whisper_res.avg_logprob,
            no_speech_prob=whisper_res.no_speech_prob,
            inference_ms=total_ms,
            detected_language="hne",
        )

    return Transcript(
        text=whisper_res.text,
        avg_logprob=whisper_res.avg_logprob,
        no_speech_prob=whisper_res.no_speech_prob,
        inference_ms=total_ms,
        detected_language=whisper_res.detected_language,
    )
