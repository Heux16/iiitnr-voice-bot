"""Circuit breaker to ensure invalid provider responses are not shown to users."""

from __future__ import annotations

import re

from app.citations import extract_cited_pages

_PAGE_CITATION_RE = re.compile(r"\b(?:page|halaman)\s*:?\s*\d{1,4}\b", re.IGNORECASE)
_ERROR_MARKERS = (
    "⚠️",
    "not_found",
    "resource_exhausted",
    "rate limit",
    "api key",
)
_REFUSAL_MARKERS = (
    "नहीं मिली",
    "नहीं मिला",
    "जानकारी नहीं",
    "जानकारी नइ",
    "नइ मिले हे",
    "नइ मिले",
    "not found",
    "tidak ditemukan",
    "not mentioned in the provided",
    "not available in the documents",
    "not contained in the provided",
    "does not contain information",
    "do not have information",
    "do not have that specific information",
    "don't have information",
    "can only assist with official academic",
    "उपलब्ध दस्तावेजों में नहीं",
    "शैक्षणिक दस्तावेज म नइ",
    "दस्तावेज म नइ",
    "मेरे पास जानकारी",
    "मेरे पास उपलब्ध नहीं",
    "मोर मेर उपलब्ध नइ",
    "मोर मेर जानकारी",
    "मोर मेर एखर जानकारी",
    "केवल संस्थान के",
    "केवल उपलब्ध शैक्षणिक",
)


def has_page_citation(answer: str) -> bool:
    """True if the answer contains at least one page citation."""
    return bool(answer and _PAGE_CITATION_RE.search(answer))


def is_refusal_answer(answer: str) -> bool:
    """True if the answer is a recognized safe refusal or out-of-scope deflection."""
    if not answer:
        return False
    lowered = answer.lower()
    return any(marker in lowered for marker in _REFUSAL_MARKERS)


def is_safe_answer(answer: str) -> bool:
    """
    Minimum validation before an answer is displayed.

    Circuit breaker for unsafe conditions:
    1. Provider returns an error message as answer text;
    2. Model ignores prompt and returns generic text without citation.
    """
    if not answer or not answer.strip():
        return False
    lowered = answer.lower()
    if any(marker.lower() in lowered for marker in _ERROR_MARKERS):
        return False
    if is_refusal_answer(answer):
        return True
    return has_page_citation(answer)


def diagnose_answer(answer: str, context_pages: set[int]) -> tuple[str, str] | None:
    """Return a safe diagnostic code/message when a generated answer is blocked.

    Never include raw provider response here: error bodies and model output
    can contain user or configuration data.
    """
    if not answer or not answer.strip():
        return "empty_response", "Provider returned an empty response."

    lowered = answer.lower()
    if any(marker.lower() in lowered for marker in _ERROR_MARKERS):
        if any(token in lowered for token in (
            "quota", "rate limit", "usage limit", "batas penggunaan", "429", "resource_exhausted"
        )):
            return "provider_rate_limit", "Provider rejected request due to quota or rate limit (HTTP 429)."
        if any(token in lowered for token in ("api key", "api_key", "authentication", "401")):
            return "provider_auth", "Provider rejected authentication (API key or HTTP 401)."
        if any(token in lowered for token in ("404", "not_found", "model not found")):
            return "provider_model_or_endpoint", "Provider model or endpoint not found (HTTP 404)."
        if "model_disabled" in lowered:
            return "provider_models_unavailable", "Provider model is disabled or unavailable; fallback models also failed."
        return "provider_error", "Provider returned an error; raw details hidden."

    # Polite refusals and deflections legitimately do not cite document pages
    if is_refusal_answer(answer):
        return None

    if not has_page_citation(answer):
        return "missing_page_citation", "Answer does not contain a citation in 'Page N' format."

    cited_pages = set(extract_cited_pages(answer))
    invalid_pages = sorted(cited_pages - context_pages)
    if invalid_pages:
        available = ", ".join(map(str, sorted(context_pages))) or "none"
        invalid = ", ".join(map(str, invalid_pages))
        return (
            "citation_outside_context",
            f"Page citation {invalid} is not in retrieval context; available pages: {available}.",
        )

    return None
