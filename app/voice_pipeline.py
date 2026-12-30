"""
voice_pipeline.py — Streamlit-free RAG + streaming sentence pipeline for voice calls.

Extracted from the core flow in `app/main_streamlit.py` so phone bridges (Option A via
Phone Link / virtual cable) and future cloud telephony gateways (Exotel / Plivo / Twilio)
can run the exact same retrieval, language detection, prompt building, and low-latency
sentence streaming without importing Streamlit.

CLI quick-test (from uajy-academic-rag-chatbot/):
    python -m app.voice_pipeline "BTech CSE ki fees kitni hai"
"""
from __future__ import annotations

import logging
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator

from app.answer_guard import is_refusal_answer
from app.citations import strip_inline_source_lines
from app.config import DEFAULT_RETRIEVAL_CONFIG, RetrievalConfig
from app.entity_normalizer import mentions_faculty_name, normalize_query_for_retrieval
from app.faq_cache import SemanticFaqCache
from app.llm_client import call_llm_stream, warm_up_client
from app.prompt_builder import (
    build_no_context_response,
    build_prompt,
    detect_query_language,
)
from app.query_rewriter import needs_rewrite
from app.retrieval import HybridRetriever, RetrievalOutcome

LOGGER = logging.getLogger(__name__)

# Split on Hindi/Chhattisgarhi Danda, ?, !, newline, or English period followed by whitespace.
_SENTENCE_DELIM_RE = re.compile(r"([।?!\n]|\.\s+)")
_FIRST_CLAUSE_DELIM_RE = re.compile(r"([,:]\s+)")
_MARKDOWN_NOISE_RE = re.compile(r"[*_`#>]+|📄")
_SOURCE_PREFIX_RE = re.compile(r"^\s*(?:📄\s*)?(?:source|sumber)\s*:", re.IGNORECASE)

# Appended to system_instruction when answering a live phone call.
_PHONE_STYLE_ADDENDUM = """

LIVE PHONE CALL RULES (STRICT):
- You are speaking live over a phone call. The caller was ALREADY greeted when the call started — do NOT repeat "नमस्ते", "जय जोहार", or "Hello" unless the caller just said hello.
- Keep your answer crisp, warm, and conversational: 2 to 4 short spoken sentences (aim for under 70 words). If details are long, give the key facts and ask if they want more details.
- NEVER output markdown formatting, bullet lists, emojis, or a "Source: Page ..." line. Speak plain natural sentences only.
- Spell out all numbers, fees, dates, and percentages as spoken words in the response language (never raw digits).
"""

_PHONE_REFUSAL_BY_LANG = {
    "chhattisgarhi": (
        "मोला माफ करहू, ये जानकारी अभी मोर मेर उपलब्ध नइ हे। "
        "कृपा करके आप IIIT नया रायपुर के शैक्षणिक कार्यालय ले संपर्क करहू या दूसरा सवाल पूछहू।"
    ),
    "english": (
        "I am sorry, I do not have that information right now. "
        "Please contact the IIIT Naya Raipur Academic Affairs office, or feel free to ask another question."
    ),
    "hindi": (
        "माफ़ कीजिए, यह जानकारी अभी मेरे पास उपलब्ध नहीं है। "
        "कृपया अधिक जानकारी के लिए आई आई आई टी नया रायपुर के शैक्षणिक कार्यालय से संपर्क करें, या कोई और सवाल पूछें।"
    ),
}


def clean_spoken_sentence(text: str) -> str:
    """Strip inline citations, markdown tokens, and excess whitespace before TTS."""
    cleaned = strip_inline_source_lines(text)
    if not cleaned or _SOURCE_PREFIX_RE.match(cleaned):
        return ""
    cleaned = _MARKDOWN_NOISE_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


class SentenceChunker:
    """
    Incremental sentence splitter for low-latency LLM -> TTS streaming.

    Emits the first clause early (at comma/colon once >= 6 words) so TTS starts speaking
    faster, then splits subsequent text on full sentence boundaries (>= 3 words).
    """

    def __init__(self, min_words: int = 3, first_clause_min_words: int = 6) -> None:
        self._min_words = min_words
        self._first_clause_min_words = first_clause_min_words
        self._buf = ""
        self._first_emitted = False

    def feed(self, chunk: str) -> list[str]:
        if not chunk:
            return []
        self._buf += chunk
        emitted: list[str] = []

        parts = _SENTENCE_DELIM_RE.split(self._buf)
        if len(parts) > 1:
            candidate = "".join(parts[:-1]).strip()
            if candidate and len(candidate.split()) >= self._min_words:
                cleaned = clean_spoken_sentence(candidate)
                if cleaned:
                    emitted.append(cleaned)
                    self._first_emitted = True
                self._buf = parts[-1]

        if not emitted and not self._first_emitted:
            clause = _FIRST_CLAUSE_DELIM_RE.split(self._buf, maxsplit=1)
            if len(clause) == 3:
                leading = (clause[0] + clause[1]).strip()
                if len(leading.split()) >= self._first_clause_min_words:
                    cleaned = clean_spoken_sentence(leading)
                    if cleaned:
                        emitted.append(cleaned)
                        self._first_emitted = True
                    self._buf = clause[2]

        return emitted

    def flush(self) -> list[str]:
        tail = clean_spoken_sentence(self._buf)
        self._buf = ""
        return [tail] if tail else []


@dataclass
class VoiceTurnStats:
    query: str
    detected_language: str = "hindi"
    refused: bool = False
    was_rewritten: bool = False
    faq_cache_hit: bool = False
    effective_query: str = ""
    cancelled: bool = False
    retrieve_ms: float = 0.0
    first_token_ms: float | None = None
    first_sentence_ms: float | None = None
    total_ms: float = 0.0
    sentences: list[str] = field(default_factory=list)
    full_text: str = ""


class VoicePipeline:
    """Reusable, Streamlit-free RAG + streaming sentence generator."""

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        config: RetrievalConfig = DEFAULT_RETRIEVAL_CONFIG,
        llm_stream_fn: Callable[..., Iterator[str]] = call_llm_stream,
        faq_cache: SemanticFaqCache | None = None,
        enable_faq_cache: bool | None = None,
    ) -> None:
        self._retriever = retriever
        self._config = config
        self._llm_stream_fn = llm_stream_fn
        use_cache = (retriever is None) if enable_faq_cache is None else enable_faq_cache
        if faq_cache is not None:
            self._faq_cache: SemanticFaqCache | None = faq_cache
        elif use_cache:
            self._faq_cache = SemanticFaqCache()
        else:
            self._faq_cache = None

    @property
    def retriever(self) -> HybridRetriever:
        if self._retriever is None:
            self._retriever = HybridRetriever()
        return self._retriever

    def warm_up(self) -> None:
        """Load the FAISS/BM25 index, warm up the Gemini client, and pre-embed FAQs."""
        _ = self.retriever
        warm_up_client()
        if self._faq_cache is not None:
            try:
                self._faq_cache.warm_up()
            except Exception as exc:
                LOGGER.warning("FAQ cache warmup skipped: %s", exc)

    def stream_answer(
        self,
        query: str,
        chat_history: list[dict[str, str]] | None = None,
        *,
        lang_hint: str | None = None,
        session_lang: str | None = None,
        phone_mode: bool = True,
        cancel_event: threading.Event | None = None,
        stats_out: VoiceTurnStats | None = None,
    ) -> Iterator[str]:
        """
        Retrieve context and yield clean spoken sentences one by one.

        Pass a mutable `VoiceTurnStats(query=query)` in `stats_out` to read timing,
        detected language, and the complete response once iteration finishes.
        """
        t0 = time.perf_counter()
        stats = stats_out if stats_out is not None else VoiceTurnStats(query=query)
        history = list(chat_history or [])

        def _cancelled() -> bool:
            return bool(cancel_event is not None and cancel_event.is_set())

        if _cancelled():
            stats.cancelled = True
            stats.total_ms = (time.perf_counter() - t0) * 1000
            return

        if self._retriever is not None:
            reload_fn = getattr(self._retriever, "reload_if_updated", None)
            if callable(reload_fn) and reload_fn() and self._faq_cache is not None:
                self._faq_cache.clear_runtime_cache()

        detected_lang = detect_query_language(
            query,
            hint_lang=lang_hint,
            session_lang=session_lang,
        )
        normalized_query = normalize_query_for_retrieval(query)

        if self._faq_cache is not None:
            hit = self._faq_cache.lookup(
                normalized_query,
                detected_lang,
                chat_history=history,
            )
            if hit is not None and not _cancelled():
                stats.faq_cache_hit = True
                stats.detected_language = detected_lang
                stats.effective_query = normalized_query
                elapsed = (time.perf_counter() - t0) * 1000
                stats.retrieve_ms = elapsed
                stats.first_token_ms = elapsed
                emitted_any: list[str] = []
                for raw_sent in re.split(r"(?<=[।?!.])\s+", hit.answer.strip()):
                    if _cancelled():
                        stats.cancelled = True
                        break
                    cleaned = clean_spoken_sentence(raw_sent)
                    if not cleaned:
                        continue
                    if stats.first_sentence_ms is None:
                        stats.first_sentence_ms = (time.perf_counter() - t0) * 1000
                    stats.sentences.append(cleaned)
                    emitted_any.append(cleaned)
                    yield cleaned
                stats.full_text = " ".join(emitted_any).strip()
                stats.total_ms = (time.perf_counter() - t0) * 1000
                return

        t_ret = time.perf_counter()
        outcome: RetrievalOutcome = self.retriever.retrieve(
            query,
            config=self._config,
            chat_history=history,
        )
        stats.retrieve_ms = (time.perf_counter() - t_ret) * 1000
        stats.was_rewritten = outcome.was_rewritten
        stats.effective_query = outcome.effective_query

        detected_lang = detect_query_language(
            outcome.original_query,
            hint_lang=lang_hint,
            session_lang=session_lang,
        )
        stats.detected_language = detected_lang

        if _cancelled():
            stats.cancelled = True
            stats.total_ms = (time.perf_counter() - t0) * 1000
            return

        if self._retriever is not None:
            reload_fn = getattr(self._retriever, "reload_if_updated", None)
            if callable(reload_fn) and reload_fn() and self._faq_cache is not None:
                self._faq_cache.clear_runtime_cache()

        if outcome.refused:
            stats.refused = True
            refusal = (
                _PHONE_REFUSAL_BY_LANG.get(detected_lang, _PHONE_REFUSAL_BY_LANG["hindi"])
                if phone_mode
                else build_no_context_response(language=detected_lang)
            )
            stats.sentences.append(refusal)
            stats.full_text = refusal
            stats.first_sentence_ms = (time.perf_counter() - t0) * 1000
            stats.total_ms = stats.first_sentence_ms
            yield refusal
            return

        system_prompt, user_prompt = build_prompt(
            outcome.original_query,
            outcome.contexts,
            history,
            language=detected_lang,
        )
        if phone_mode:
            system_prompt = system_prompt + _PHONE_STYLE_ADDENDUM

        chunker = SentenceChunker()
        raw_parts: list[str] = []

        for token_chunk in self._llm_stream_fn(user_prompt, system_instruction=system_prompt):
            if _cancelled():
                stats.cancelled = True
                break
            if not token_chunk:
                continue
            if stats.first_token_ms is None:
                stats.first_token_ms = (time.perf_counter() - t0) * 1000
            raw_parts.append(token_chunk)

            for sentence in chunker.feed(token_chunk):
                if stats.first_sentence_ms is None:
                    stats.first_sentence_ms = (time.perf_counter() - t0) * 1000
                stats.sentences.append(sentence)
                yield sentence

        if not stats.cancelled:
            for sentence in chunker.flush():
                if stats.first_sentence_ms is None:
                    stats.first_sentence_ms = (time.perf_counter() - t0) * 1000
                stats.sentences.append(sentence)
                yield sentence

        stats.full_text = clean_spoken_sentence("".join(raw_parts))
        stats.total_ms = (time.perf_counter() - t0) * 1000

        if not stats.cancelled and not outcome.refused and stats.full_text:
            if is_refusal_answer(stats.full_text):
                stats.refused = True

        if (
            self._faq_cache is not None
            and not stats.cancelled
            and not stats.refused
            and stats.full_text
            and not outcome.was_rewritten
            and not needs_rewrite(normalized_query, history, translate_indic=False)
            and not mentions_faculty_name(normalized_query)
        ):
            try:
                self._faq_cache.put_runtime(normalized_query, detected_lang, stats.full_text)
            except Exception as exc:
                LOGGER.debug("FAQ runtime cache store skipped: %s", exc)


def _cli() -> int:
    if len(sys.argv) < 2:
        print("Usage: python -m app.voice_pipeline \"<question>\"")
        return 2
    question = " ".join(sys.argv[1:])
    pipeline = VoicePipeline()
    stats = VoiceTurnStats(query=question)
    print(f"[Q] {question}")
    for idx, sentence in enumerate(pipeline.stream_answer(question, stats_out=stats), 1):
        print(f"  [{idx}] {sentence}")
    print(
        f"[stats] lang={stats.detected_language} refused={stats.refused} "
        f"retrieve={stats.retrieve_ms:.0f}ms first_sent={stats.first_sentence_ms or 0:.0f}ms "
        f"total={stats.total_ms:.0f}ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
