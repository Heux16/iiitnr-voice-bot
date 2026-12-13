"""
query_rewriter.py — Rewrite follow-up questions into standalone queries before retrieval.

Problem solved:
    Retrieval operates per-query without conversation memory. When a user asks
    "what are the requirements?" after discussing leave of absence, the embedding
    of that sentence alone carries little signal — retrieving random chunks that mention
    "requirements". The chat history is passed to the final answer LLM, but by then
    the wrong context has already been retrieved.

    The solution is rewriting follow-up questions into standalone form
    ("what are the requirements for academic leave of absence?") BEFORE retrieval runs.

Cost saving:
    Rewriting every query would add an extra LLM call per turn. However, most questions
    are already standalone. Heuristics filter queries first; the LLM is only called
    when the question clearly depends on prior context.

This module is **fail-safe**: any failure falls back to the original query.
"""

from __future__ import annotations

import re

from app.llm_client import call_utility_llm

#: Indicators that a question refers to something mentioned previously.
_REFERENTIAL_MARKERS = (
    # English referential pronouns and anaphora
    "it", "they", "them", "that", "this", "these", "those", "their", "his", "her", "its",
    "the former", "the latter", "previous", "earlier", "above",
    "how about", "what about", "then", "next", "also", "besides",
    "how long", "why", "is that so", "for example", "details", "difference",
    # Hindi / Hinglish referential markers
    "iska", "iski", "iske", "uska", "uski", "uske", "inka", "inki", "inke", "unka", "unki", "unke",
    "ye", "yeh", "wo", "woh", "wahan", "yahan", "idhar", "udhar",
    "aur", "aur bhi", "aur batao", "dusra", "agla", "pichla",
    "phir", "fir", "usme", "isme", "unme", "inme", "isse", "usse",
    # Chhattisgarhi referential markers
    "okhar", "ekhar", "oman", "eman", "tahar", "hamar", "aau",
    # Devanagari referential markers
    "इसका", "इसकी", "इसके", "उसका", "उसकी", "उसके", "इनका", "उनकी", "उनके",
    "यह", "वह", "ये", "वो", "वहाँ", "यहाँ", "और", "भी", "दूसरा", "अगला", "पिछला",
    "फिर", "उसमें", "इसमें", "ओखर", "एखर", "ओमन", "एमन", "अउ",
    # Upstream Indonesian markers (retained for backward compatibility)
    "itu", "tersebut", "tadi", "sebelumnya", "yang mana", "kalau",
    "bagaimana dengan", "gimana dengan", "terus", "lalu", "kemudian",
    "dia", "mereka", "nya", "ini", "begitu", "sama seperti",
    "berapa lama", "kenapa", "mengapa", "apakah begitu", "selain itu",
    "contohnya", "misalnya", "detailnya", "lengkapnya", "bedanya",
)

#: Strong Indic and Chhattisgarhi question/predicate words in Roman script.
#: The presence of even ONE of these words strongly indicates Hinglish or Romanized Chhattisgarhi.
_STRONG_INDIC_WORDS = frozenset({
    # Interrogatives (Hindi / Chhattisgarhi)
    "kya", "kyu", "kyon", "kaise", "kaisa", "kaisi", "kaisan", "kisan", "kitna", "kitni", "kitne",
    "kahan", "kaha", "kab", "kisko", "kiska", "kiski", "kiske", "kaun", "kaunsa", "kaunsi",
    "katek", "kaabar", "kabar", "kon", "konse",
    # Dialect / auxiliary predicates
    "hawe", "heve", "laghi", "milhi", "jaahi", "aahi", "rahithan", "rahithe",
    "batao", "bataiye", "batawa", "bataw", "batado",
    "chahiye", "milega", "milegi", "milenge",
    "hoga", "hogi", "honge",
    # Dialect pronouns
    "okhar", "ekhar", "oman", "eman",
})

#: Moderate Indic connectors/pronouns in Roman script.
#: Requires at least TWO distinct matches (or combination with question) to avoid false positives.
_MODERATE_INDIC_WORDS = frozenset({
    "hai", "hain", "tha", "thi", "liye", "bhi", "aur", "iska", "iski", "iske",
    "uska", "uski", "uske", "inka", "inki", "inke", "unka", "unki", "unke",
    "wahan", "yahan", "idhar", "udhar", "agla", "pichla", "dusra",
    "karna", "karne", "karte", "wale", "wali", "wala",
    "lagta", "lagti", "lagte", "milta", "milti", "milte",
    "sakta", "sakti", "sakte", "usme", "isme", "isse", "usse",
    "aau", "tahar", "hamar", "baare",
})

#: Questions with this many raw words or fewer almost certainly require context.
_SHORT_QUERY_WORD_LIMIT = 4

#: Number of previous messages used as rewrite context.
_HISTORY_WINDOW = 6

#: Character limit for each history message to keep prompt concise.
_HISTORY_MESSAGE_CHAR_LIMIT = 400

REWRITE_SYSTEM_PROMPT = """Rewrite the user's question into one concise, standalone academic English search query for IIIT Naya Raipur (IIIT-NR) FAISS and BM25 retrieval.

Rules:
1. Translate Hindi (Devanagari/Hinglish) and Chhattisgarhi (Devanagari/Roman) into formal academic English.
   Glossary: कतेक/katek=how much/cutoff, हावे/heve/hawe=is, काबर/kabar=why, कइसे/kaise/kisan=how/procedure, ओखर/okhar=its/their, एखर/ekhar=this, अउ/aau=and, लागही/laghi=costs/required, मिलही/milhi=eligibility/obtained.
2. Replace pronouns/follow-ups ("it", "that", "iska", "uska", "okhar", "And for ECE?") with the exact topic from conversation history.
3. Preserve acronyms: JoSAA, CSAB, JEE Main, GATE, CCMT, CSE, DSAI, ECE, CPI, SPI, CGPA, SGPA, IIIT-NR.
4. Add high-signal academic terms (cutoff rank, fee structure, hostel, eligibility, credits). Output ONLY the single English question—no answers, prefixes, quotes, or markdown.
5. Treat generic references ("the college", "campus", noisy phonetic Devanagari ASR) as IIIT Naya Raipur (IIIT-NR). Denoise phonetic typos (e.g. "कलेझ रापू ले कतक दूरिहा" -> "How far is IIIT Naya Raipur campus from Raipur city?"). Map generic college fee questions to B.Tech tuition, hostel, and mess fee structure (not vocational training).

Examples:
- History: [User: "Hostel facilities?", Assistant: "IIIT-NR has separate hostels..."] | Follow-up: "Okhar fees katek hawe aau mess charge kitna laghi?" -> What is the fee structure for hostel accommodation and mess charges at IIIT-NR?
- History: None | Question: "CSE ki opening rank kya hai" -> What is the opening rank for B.Tech Computer Science and Engineering (CSE) admission at IIIT-NR?
- History: [User: "Can I take academic leave?", Assistant: "Academic leave can be granted..."] | Follow-up: "How long maximum?" -> What is the maximum duration allowed for academic leave of absence?"""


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


def is_indic_or_hinglish(query: str) -> bool:
    """
    Check if a query contains Hindi or Chhattisgarhi in Devanagari or Romanized (Hinglish) script.
    """
    if not query:
        return False

    # Devanagari script (Hindi, Chhattisgarhi, Marathi, etc.)
    if re.search(r"[\u0900-\u097F]", query):
        return True

    # Tokenize lowercased alphanumeric words
    tokens = re.findall(r"\b[a-zA-Z]+\b", query.lower())
    if not tokens:
        return False

    unique_tokens = set(tokens)
    strong_matches = sum(1 for t in unique_tokens if t in _STRONG_INDIC_WORDS)
    if strong_matches >= 1:
        return True

    moderate_matches = sum(1 for t in unique_tokens if t in _MODERATE_INDIC_WORDS)
    return moderate_matches >= 2


def needs_rewrite(
    query: str,
    chat_history: list[dict] | None,
    *,
    translate_indic: bool = True,
) -> bool:
    """
    Determine whether a query needs rewriting, without calling an LLM.

    True if:
    - ``translate_indic`` is True and the query contains Hindi / Chhattisgarhi
      (Devanagari or Romanized/Hinglish), which must be translated to English.
    - Conversation history exists AND the question appears context-dependent (short or referential).

    Args:
        query: User's latest question.
        chat_history: Prior conversation history.
        translate_indic: Whether standalone Indic queries should trigger LLM translation.
    """
    cleaned = normalize_spoken_acronyms(query)
    stripped = cleaned.strip()
    if not stripped:
        return False

    # Indic (Devanagari or Hinglish / Chhattisgarhi) needs English translation when enabled
    if translate_indic and is_indic_or_hinglish(stripped):
        return True

    if not chat_history:
        return False

    # Need at least one prior assistant message to refer to.
    if not any(msg.get("role") == "assistant" for msg in chat_history):
        return False

    if len(stripped.split()) <= _SHORT_QUERY_WORD_LIMIT:
        return True

    lowered = stripped.lower()

    return any(
        re.search(
            rf"(?<![\w\u0900-\u097F]){re.escape(marker)}(?![\w\u0900-\u097F])",
            lowered,
        )
        for marker in _REFERENTIAL_MARKERS
    )


def build_rewrite_prompt(query: str, chat_history: list[dict] | None = None) -> str:
    """Construct rewrite prompt from recent conversation history window."""
    if not chat_history:
        return f"LATEST USER QUESTION:\n{query}\n\nStandalone rewritten question:"

    recent = chat_history[-_HISTORY_WINDOW:]

    parts = ["CONVERSATION HISTORY:"]
    for msg in recent:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = (msg.get("content") or "").strip()
        if len(content) > _HISTORY_MESSAGE_CHAR_LIMIT:
            content = content[:_HISTORY_MESSAGE_CHAR_LIMIT].rsplit(" ", 1)[0] + " …"
        parts.append(f"{role}: {content}")

    parts.append(f"\nLATEST USER QUESTION:\n{query}")
    parts.append("\nStandalone rewritten question:")
    return "\n".join(parts)


def _sanitize(raw: str, fallback: str) -> str:
    """
    Clean up model response and reject invalid output.
    """
    if not raw:
        return fallback

    text = raw.strip()

    # Take first non-empty line
    for line in text.splitlines():
        if line.strip():
            text = line.strip()
            break

    text = re.sub(r'^["\'`]+|["\'`]+$', "", text).strip()
    text = re.sub(
        r"^(standalone question|rewritten question|standalone english question|rewritten query|search query|english query|query|answer|pertanyaan mandiri|hasil penulisan ulang|jawaban)\s*[:\-]\s*",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    text = re.sub(r"^\*\*(.+?)\*\*$", r"\1", text).strip()
    text = re.sub(r'^["\'`]+|["\'`]+$', "", text).strip()

    if not text:
        return fallback

    words = text.split()
    # Reject truncated under-generated query outputs (e.g. "What", "What is", "What is the")
    if len(words) == 1 and words[0].lower().rstrip("?") in {
        "what", "how", "who", "when", "where", "why", "which", "is", "are"
    }:
        return fallback
    if len(words) <= 4 and words[-1].lower().rstrip("?") in {
        "is", "the", "a", "an", "are", "of", "for", "to", "in", "and", "or", "on", "at"
    }:
        return fallback

    # Model answering the question directly instead of rewriting
    if len(words) > 40:
        return fallback

    return text


def rewrite_query(
    query: str,
    chat_history: list[dict] | None,
    api_key: str | None = None,
    force: bool = False,
) -> str:
    """
    Rewrite follow-up or cross-lingual question into a standalone English query using utility LLM.

    Fail-safe: any failure returns the original query.
    """
    if not query or not query.strip():
        return query

    cleaned_query = normalize_spoken_acronyms(query)

    if not force and not needs_rewrite(cleaned_query, chat_history):
        return cleaned_query

    is_indic = is_indic_or_hinglish(cleaned_query)
    if not chat_history and not is_indic and not force:
        return cleaned_query

    prompt = build_rewrite_prompt(cleaned_query, chat_history)

    try:
        raw_response = call_utility_llm(
            prompt,
            system_instruction=REWRITE_SYSTEM_PROMPT,
            max_tokens=64,
            api_key=api_key,
        )
        return _sanitize(raw_response, fallback=cleaned_query)
    except Exception:
        return cleaned_query
