"""
entity_normalizer.py — Phonetic and domain-entity normalization for noisy voice STT queries.

Repairs common Indian-English, Hindi, and Chhattisgarhi phone-STT misrecognitions of
IIIT-NR institute terms, degree/department acronyms, and faculty names prior to retrieval.
"""
from __future__ import annotations

import difflib
import re
from functools import lru_cache
from pathlib import Path

from app.config import DATA_DIR

_DEV_PRE = r"(?:^|(?<=[\s,।?!.\"'()\-]))"
_DEV_POST = r"(?=$|[\s,।?!.\"'()\-])"

# Canonical English name -> known Devanagari / phone-STT phonetic spellings
_BUILTIN_FACULTY_VARIANTS: dict[str, tuple[str, ...]] = {
    "Santosh Kumar": (
        "संतोष कुमार", "सन्तोष कुमार", "संतोष कमारह", "संतोष कुमारह",
        "संतोष कमार", "संतोस कुमार", "संतोस कमार",
    ),
    "Abhishek Sharma": ("अभिषेक शर्मा", "अभिशेक शर्मा"),
    "Anurag Singh": ("अनुराग सिंह", "अनुराग सिंघ"),
    "Vinay Kumar": ("विनय कुमार", "विनय कमार"),
    "Ramakrishna Bandi": ("रामकृष्ण बंदी", "रामकृष्णा बंदी", "रामकृष्ण बांदी"),
    "Punya Prasanna Paltani": ("पुण्य प्रसन्न पलतानी", "पुण्य प्रसन्न पल्तानी", "पलतानी"),
    "Srinivasa K G": ("श्रीनिवासा के जी", "श्रीनिवास के जी", "श्रीनिवासा"),
    "Kavita Jaiswal": ("कविता जायसवाल", "कविता जैसवाल"),
    "Shailesh Khapre": ("शैलेश खापरे", "शैलेश खपरे"),
    "Manoj Kumar Majumder": ("मनोज कुमार मजूमदार", "मनोज मजुमदार"),
    "Mithilesh Kumar Chaube": ("मिथिलेश कुमार चौबे", "मिथिलेश चौबे"),
    "Deepika Gupta": ("दीपिका गुप्ता",),
    "Avantika Singh": ("अवंतिका सिंह",),
    "Ruhul Amin": ("रूहुल अमीन", "रूहूल अमीन"),
    "Maifuz Ali": ("मैफुज अली", "मैफूज अली"),
    "Shrivishal Tripathi": ("श्रीविशाल त्रिपाठी",),
    "Sresha Yadav": ("श्रेषा यादव",),
    "Bipin Chandra Mandi": ("बिपिन चंद्र मंडी", "बिपिन मंडी"),
    "Satyanarayana Vollala": ("सत्यनारायण वोल्लाला", "सत्यनारायण वोलाला"),
    "Lakhindar Murmu": ("लखिंदर मुर्मू", "लखिन्दर मुर्मू"),
    "Amit Kumar Agrawal": ("अमित कुमार अग्रवाल",),
    "Aruna Shukla": ("अरुणा शुक्ला",),
    "Chandra Shekhar Nishad": ("चंद्र शेखर निषाद", "चन्द्रशेखर निषाद"),
    "Nisha Rani Mahato": ("निशा रानी महतो",),
    "Shashi Tiwari": ("शशि तिवारी",),
    "Vijaya J": ("विजया जे", "विजया"),
    "Kumar Gaurav Atram": ("कुमार गौरव अत्रम",),
    "Mallikharjuna Rao K": ("मल्लिकार्जुन राव", "मल्लिकार्जुना राव"),
    "Shubhangi Nema": ("शुभांगी नेमा",),
    "Srishti Bachwani": ("सृष्टि बचवानी",),
    "Darash Adhari": ("दरश अधारी",),
}

_FACULTY_STOP_WORDS = frozenset({
    "के", "का", "की", "को", "से", "में", "म", "मा", "पर", "बर", "ला", "ले",
    "बारे", "कौन", "कहाँ", "क्या", "कैसे", "बताओ", "बताइए", "बताव", "पढ़ाते",
    "पढ़ाती", "हैं", "है", "हूँ", "हो", "हे", "हावे", "सर", "मैम", "जी",
    "who", "is", "are", "about", "what", "does", "teach", "teaches", "the", "of", "in",
    "at", "from", "to", "for", "with", "on", "and", "or", "has", "have", "did",
})

_TITLE_RE = re.compile(
    rf"{_DEV_PRE}(डॉक्टर|डॉ\.?|डाक्टर|दोक्टर|डौक्टर|Dr\.?|प्रोफेसर|Prof\.?){_DEV_POST}\s+([^\n?।!,]+)",
    re.IGNORECASE,
)

# Ordered deterministic STT cleanup rules
_PHONETIC_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bDSPM\s+IIIT[-\s]*NR\b", re.IGNORECASE), "IIIT Naya Raipur"),
    (re.compile(r"\bIIIT[-\s]*NR\b", re.IGNORECASE), "IIIT Naya Raipur"),
    (
        re.compile(
            r"(?:अन\s*)?(?:प्रिबल|ट्रिपल|ट्रिपिल|त्रिपल|रेपल|रिबल|Triple)\s*"
            r"(?:I\s*I\s*T|I\s*T|आई\s*आई\s*टी|आई\s*टी|ाईटी|ईटी|इटी|eye\s*tea|I\.T\.)",
            re.IGNORECASE,
        ),
        "IIIT",
    ),
    (re.compile(r"आई\s*आई\s*आई\s*टी"), "IIIT"),
    (re.compile(rf"{_DEV_PRE}(?:आय\s*ई\s*टी|आय\s*आई\s*टी){_DEV_POST}"), "IIIT"),
    (re.compile(r"नयाराय\s*पूरमिं"), "नया रायपुर में"),
    (
        re.compile(
            r"(?:नया\s*राई\s*पूर|नयारईपूर|नयाराय\s*पुर|नयाराय\s*पूर|नारय\s*पुर|नया\s*रापुर)"
        ),
        "नया रायपुर",
    ),
    (re.compile(r"\bR\.?A\.?P\.?U\.?R\.?\b", re.IGNORECASE), "रायपुर"),
    (re.compile(rf"{_DEV_PRE}(?:रापू|रैपोर){_DEV_POST}"), "रायपुर"),
    (re.compile(rf"{_DEV_PRE}(?:दोक्टर|डाक्टर|डक्टर|डाॅक्टर|डौक्टर){_DEV_POST}"), "डॉक्टर"),
    (re.compile(rf"{_DEV_PRE}संतोस{_DEV_POST}"), "संतोष"),
    (re.compile(rf"{_DEV_PRE}(?:कमारह|कुमारह|कुमारा){_DEV_POST}"), "कुमार"),
    (re.compile(rf"{_DEV_PRE}(?:पालेज|कलेझ|कालज|कालेज){_DEV_POST}"), "कॉलेज"),
    (re.compile(r"कितनी\s+फीस\s+जाति\s+ह(?:ै|े)?"), "कितनी फीस लगती है"),
    (re.compile(r"फीस\s+जाति\s+ह(?:ै|े)?"), "फीस लगती है"),
    (re.compile(r"फेस\s+करता\s+ह(?:ै|े)?"), "फीस कितनी है"),
    (re.compile(r"फीस\s+के\s+(?:दनी|तनी)"), "फीस कितनी"),
    (re.compile(rf"{_DEV_PRE}फीस\s+(?:कितनि|केतनी){_DEV_POST}"), "फीस कितनी"),
    (re.compile(rf"{_DEV_PRE}(?:होस्टेल्स|हॉस्टेल्स|होस्टल|हास्टल|हॉस्टेल){_DEV_POST}"), "हॉस्टल"),
    (re.compile(rf"{_DEV_PRE}इस्थित{_DEV_POST}"), "स्थित"),
    (re.compile(rf"{_DEV_PRE}फॉम{_DEV_POST}"), "फॉर्म"),
    (re.compile(r"फॉर्म\s+मेरना"), "फॉर्म भरना"),
    (re.compile(rf"{_DEV_PRE}(?:स्कालरसिप|स्कॉलरसिप|स्कालरशिप|छात्रवृति){_DEV_POST}"), "छात्रवृत्ति"),
    (re.compile(rf"{_DEV_PRE}(?:रीजरवेसन|रिजरवेसन|रिजर्वेशन|अरकयन|आरछन){_DEV_POST}"), "आरक्षण"),
    (re.compile(rf"{_DEV_PRE}परवेस{_DEV_POST}"), "प्रवेश"),
    (re.compile(r"(?:खेलकुद|खेल\s+कुदकर|खेल\s+कुद)"), "खेलकूद"),
    (re.compile(r"ठस\s*गड़"), "छत्तीसगढ़"),
    (re.compile(rf"{_DEV_PRE}(?:कत्ना|कतक){_DEV_POST}"), "कतेक"),
    (re.compile(r"टीन\s+अकाडेमिक्स"), "डीन एकेडमिक्स"),
    (re.compile(rf"{_DEV_PRE}(?:बी\s*टेक|बी\.?\s*टेक){_DEV_POST}"), "B.Tech"),
    (re.compile(rf"{_DEV_PRE}(?:एम\s*टेक|एम\.?\s*टेक){_DEV_POST}"), "M.Tech"),
    (re.compile(rf"{_DEV_PRE}(?:पी\s*एच\s*डी|पी\.?\s*एच\.?\s*डी\.?){_DEV_POST}"), "Ph.D."),
    (re.compile(rf"{_DEV_PRE}(?:सी\s*एस\s*ई|सीएसई){_DEV_POST}"), "CSE"),
    (re.compile(rf"{_DEV_PRE}(?:ई\s*सी\s*ई|ईसीई){_DEV_POST}"), "ECE"),
    (re.compile(rf"{_DEV_PRE}(?:डी\s*एस\s*ए\s*आई|डीएसएआई){_DEV_POST}"), "DSAI"),
    (re.compile(rf"{_DEV_PRE}जोसा{_DEV_POST}"), "JoSAA"),
)


@lru_cache(maxsize=1)
def load_faculty_directory_names(directory_path: Path | None = None) -> tuple[str, ...]:
    """Load canonical IIIT-NR faculty names from `faculty_directory.md` with safe fallback."""
    path = directory_path or (DATA_DIR / "faculty" / "faculty_directory.md")
    names: list[str] = []
    seen: set[str] = set()
    if path.exists():
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.startswith("|") or "Multiple Departments" in line:
                    continue
                m = re.match(r"^\|\s*\[([^\]]+)\]\([^)]+\)", line)
                if m:
                    raw = re.sub(r"\s+", " ", m.group(1)).strip()
                    title_name = raw.title() if raw.isupper() else raw
                    if title_name.lower() not in seen:
                        seen.add(title_name.lower())
                        names.append(title_name)
        except OSError:
            pass

    for name in _BUILTIN_FACULTY_VARIANTS:
        if name.lower() not in seen:
            seen.add(name.lower())
            names.append(name)
    return tuple(names)


@lru_cache(maxsize=1)
def _faculty_alias_table() -> tuple[tuple[str, str], ...]:
    """Return sorted ``(variant, canonical_english)`` pairs longest-first."""
    pairs: list[tuple[str, str]] = []
    for canonical in load_faculty_directory_names():
        pairs.append((canonical, canonical))
        for variant in _BUILTIN_FACULTY_VARIANTS.get(canonical, ()):
            pairs.append((variant, canonical))
    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    return tuple(pairs)


def _match_faculty_span(span_text: str) -> str | None:
    """Fuzzy-match a 1..3 word spoken faculty name against known variants."""
    cand = re.sub(r"\s+", " ", span_text).strip(" ,।?!.")
    if len(cand) < 4:
        return None
    cand_lower = cand.lower()

    best_name: str | None = None
    best_score = 0.0
    for variant, canonical in _faculty_alias_table():
        v_lower = variant.lower()
        if cand_lower == v_lower:
            return canonical
        score = difflib.SequenceMatcher(None, cand_lower, v_lower).ratio()
        if score > best_score:
            best_score = score
            best_name = canonical
    return best_name if best_score >= 0.72 else None


def _replace_fuzzy_faculty_after_title(text: str) -> str:
    """Resolve warped faculty names following Dr./Prof./डॉक्टर titles."""
    def _repl(match: re.Match[str]) -> str:
        title = match.group(1)
        tail = match.group(2)
        words = tail.split()
        name_words: list[str] = []
        rest_words: list[str] = []
        for idx, word in enumerate(words):
            clean_w = word.strip(",।?!.\"'()").lower()
            if idx < 3 and clean_w and clean_w not in _FACULTY_STOP_WORDS:
                name_words.append(word)
            else:
                rest_words = words[idx:]
                break

        for n in range(len(name_words), 0, -1):
            candidate = " ".join(name_words[:n])
            canonical = _match_faculty_span(candidate)
            if canonical:
                trailing = " ".join(name_words[n:] + rest_words)
                return f"{title} {canonical}" + (f" {trailing}" if trailing else "")
        return match.group(0)

    return _TITLE_RE.sub(_repl, text)


def normalize_query_for_retrieval(text: str) -> str:
    """Normalize phonetic STT warps and campus/faculty entities for retrieval."""
    if not text or not text.strip():
        return text

    normalized = text.strip()
    for pattern, replacement in _PHONETIC_RULES:
        normalized = pattern.sub(replacement, normalized)

    # Exact Devanagari faculty variant replacement (even when spoken without Dr./Prof. title)
    for variant, canonical in _faculty_alias_table():
        if re.search(r"[\u0900-\u097F]", variant):
            pat = re.compile(rf"{_DEV_PRE}{re.escape(variant)}{_DEV_POST}")
            normalized = pat.sub(canonical, normalized)

    normalized = _replace_fuzzy_faculty_after_title(normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def mentions_faculty_name(text: str) -> bool:
    """Return True when the query refers to a faculty member or academic title."""
    if not text or not text.strip():
        return False
    normalized = normalize_query_for_retrieval(text)
    if re.search(rf"{_DEV_PRE}(?:डॉक्टर|Dr\.?|प्रोफेसर|Prof\.?){_DEV_POST}", normalized, re.IGNORECASE):
        return True
    lower = normalized.lower()
    for canonical in load_faculty_directory_names():
        if canonical.lower() in lower:
            return True
    return False
