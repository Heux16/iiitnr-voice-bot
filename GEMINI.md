# IIIT-NR Academic Assistant: Development & Architectural Rules

## 1. Environment & Execution

- **Conda Environment**: Always use the dedicated conda environment for python commands, tests, and scripts:
  - Python Path: `C:\Users\ASUS\anaconda3\envs\uajy-rag\python.exe`
  - Activate: `conda activate uajy-rag`
- **Root Directory**: All module paths assume execution from the project root (`uajy-academic-rag-chatbot`).

## 2. Testing & Quality Assurance

- **Pytest Suite**: Configured via `pytest.ini` with `-ra --strict-markers --tb=short`.
  - Offline / Fast tests: Run with `pytest -m "not api"` to prevent unintended Gemini API quota consumption.
  - Live Gemini API tests: Marked explicitly with `@pytest.mark.api`.
- **Regression Checks**: Ensure core unit tests pass before introducing modifications to `rag_service.py`, `app/`, or retrieval logic.

## 3. Voice Call Persona Guardrails

When generating conversational or spoken answers:

- **Spoken Greetings**: Greet warmly on Turn 1 of a session ONLY. Subsequent follow-up responses must NOT repeat greetings; start directly with natural conversational bridges (_"जी बिल्कुल,"_, _"हाँ,"_, _"Sure,"_).
- **Zero Robotic Citations**: Strictly avoid phrases such as _"According to the provided documents..."_ or _"उपलब्ध शैक्षणिक दस्तावेजों के अनुसार..."_. The persona represents an authoritative, helpful institute academic counselor (_"संस्थान के नियमानुसार..."_ or direct facts).
- **Spoken Number Normalization**: In Hindi and Chhattisgarhi responses, numbers, years, currencies, and percentages must be spelled out phonetically in Devanagari words for TTS accuracy (e.g., _पंद्रह हज़ार रुपये_, _दस बजे रात_, _पचहत्तर प्रतिशत_).
- **Source Citations**: Append grounded references in bracketed format (e.g., `[📄 Source: Page X — Title]`) at the end for UI rendering. Do not inline source metadata into conversational sentences.

## 4. RAG Architecture Invariants

- **Retrieval Pipeline**: Hybrid Retrieval combining dense vector search (FAISS IndexFlatIP) with lexical matching (BM25 Okapi) fused via Reciprocal Rank Fusion (RRF). Default dense threshold is `0.65`.
- **SDK & Models**: Use the native `google-genai` SDK (`google-genai>=2.0.0`) with Gemini 2.5/3.5 Flash for query rewriting and answer generation.
- **Port Allocations**:
  - Streamlit UI: `http://localhost:8501`
  - STT Server (FastAPI + CUDA): `http://localhost:8001`
  - TTS Server (FastAPI Hybrid): `http://localhost:8000`
