"""
rag_service.py — Standalone Headless RAG & Agent Microservice
Powered by LangGraph, Google Gemini 2.5 Flash, and Hybrid FAISS + BM25 Retrieval.

Key Capabilities:
1. Low-Latency Token Streaming via Server-Sent Events (SSE) and WebSockets.
2. Stateful Conversational Memory per session_id using LangGraph MemorySaver.
3. Native Tool Calling:
   - `search_academic_policies`: Hybrid FAISS + BM25 search over verified IIIT-NR PDFs.
   - `send_student_email`: Asynchronous fire-and-forget SMTP/Mock email dispatcher.
4. Voice Turn Orchestration:
   - End-to-end integration with STT (:8001) and TTS (:8000).
   - First-sentence streaming TTS synthesis (<800ms Time-to-First-Audio).
   - Strict voice persona enforcement (Devanagari number words, no repeat greetings).
"""

from __future__ import annotations

import os
import sys
import re
import io
import time
import json
import uuid
import smtplib
import asyncio
import logging
import threading
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Annotated, Any, AsyncIterator, Dict, List, Optional

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("rag_service")

# Ensure project root is in sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from dotenv import load_dotenv
load_dotenv()

# Fast API & Pydantic imports
from fastapi import FastAPI, HTTPException, Request, Response, BackgroundTasks, UploadFile, File, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import contextvars

# Call Telemetry & Debug Logger
from app.call_logger import call_logger

current_call_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("current_call_id", default=None)

# LangGraph & LangChain imports
from typing_extensions import TypedDict
from langchain_core.messages import AnyMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

# Core Retrieval Engine from app/
from app.retrieval import DocumentRetriever, RetrievalCandidate

# ──────────────────────────────────────────────────────────────────────────────
# 1. Configuration & Secrets Resolver
# ──────────────────────────────────────────────────────────────────────────────

def load_gemini_key() -> str:
    """Finds GEMINI_API_KEY from environment, .env, or .streamlit/secrets.toml."""
    key = os.getenv("GEMINI_API_KEY")
    if key and key.strip():
        return key.strip()

    secrets_candidates = [
        os.path.join(CURRENT_DIR, ".streamlit", "secrets.toml"),
        os.path.join(CURRENT_DIR, "secrets.toml"),
    ]
    for p in secrets_candidates:
        if os.path.exists(p):
            try:
                import tomllib
                with open(p, "rb") as f:
                    sec = tomllib.load(f)
                    if "GEMINI_API_KEY" in sec:
                        return sec["GEMINI_API_KEY"].strip()
            except Exception as e:
                logger.warning(f"Failed to read {p}: {e}")

    raise RuntimeError("GEMINI_API_KEY not found in environment or .streamlit/secrets.toml")

GEMINI_API_KEY = load_gemini_key()
os.environ["GEMINI_API_KEY"] = GEMINI_API_KEY

SMTP_HOST = os.getenv("SMTP_HOST", "mock")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
EMAIL_FROM_NAME = os.getenv("EMAIL_FROM_NAME", "IIIT-NR Academic Assistant")
TTS_SERVICE_URL = os.getenv("TTS_SERVICE_URL", "http://127.0.0.1:8000")
STT_SERVICE_URL = os.getenv("STT_SERVICE_URL", "http://127.0.0.1:8001")
SERVICE_PORT = int(os.getenv("RAG_SERVICE_PORT", "8002"))

# ──────────────────────────────────────────────────────────────────────────────
# 2. Hindi/Chhattisgarhi Number Word Normalizer (Voice Engine Guard)
# ──────────────────────────────────────────────────────────────────────────────

_HINDI_NUMS = {
    0: 'शून्य', 1: 'एक', 2: 'दो', 3: 'तीन', 4: 'चार', 5: 'पाँच', 6: 'छह', 7: 'सात', 8: 'आठ', 9: 'नौ',
    10: 'दस', 11: 'ग्यारह', 12: 'बारह', 13: 'तेरह', 14: 'चौदह', 15: 'पंद्रह', 16: 'सोलह', 17: 'सत्रह', 18: 'अठारह', 19: 'उन्नीस',
    20: 'बीस', 21: 'इक्कीस', 22: 'बाईस', 23: 'तेईस', 24: 'चौबीस', 25: 'पच्चीस', 26: 'छब्बीस', 27: 'सत्ताईस', 28: 'अट्ठाईस', 29: 'उनतीस',
    30: 'तीस', 31: 'इकतीस', 32: 'बत्तीस', 33: 'तैंतीस', 34: 'चौंतीस', 35: 'पैंतीस', 36: 'छत्तीस', 37: 'सैंतीस', 38: 'अड़तीस', 39: 'उनतालीस',
    40: 'चालीस', 41: 'इकतालीस', 42: 'बयालीस', 43: 'तैंतालीस', 44: 'चौवालीस', 45: 'पैंतालीस', 46: 'छियालीस', 47: 'सैंतालीस', 48: 'अड़तालीस', 49: 'उनचास',
    50: 'पचास', 51: 'इक्यावन', 52: 'बावन', 53: 'तिरपन', 54: 'चौवन', 55: 'पचपन', 56: 'छप्पन', 57: 'सत्तावन', 58: 'अट्ठावन', 59: 'उनसठ',
    60: 'साठ', 61: 'इकसठ', 62: 'बासठ', 63: 'तिरसठ', 64: 'चौंसठ', 65: 'पैंसठ', 66: 'छियासठ', 67: 'सरसठ', 68: 'अड़सठ', 69: 'उनहत्तर',
    70: 'सत्तर', 71: 'इकहत्तर', 72: 'बहत्तर', 73: 'तिहत्तर', 74: 'चौहत्तर', 75: 'पचहत्तर', 76: 'छियाहत्तर', 77: 'सतहत्तर', 78: 'अठहत्तर', 79: 'उन्नासी',
    80: 'अस्सी', 81: 'इक्यासी', 82: 'बयासी', 83: 'तिरासी', 84: 'चौरासी', 85: 'पचासी', 86: 'छियासी', 87: 'सत्तासी', 88: 'अट्ठासी', 89: 'नवासी',
    90: 'नब्बे', 91: 'इक्यानवे', 92: 'बानवे', 93: 'तिरानवे', 94: 'चौरानवे', 95: 'पचानवे', 96: 'छियानवे', 97: 'सत्तानवे', 98: 'अट्ठानवे', 99: 'निन्यानवे'
}

def num_to_hindi(n: int) -> str:
    """Converts an integer to full Devanagari Hindi word format."""
    if n < 0:
        return 'माइनस ' + num_to_hindi(-n)
    if n in _HINDI_NUMS:
        return _HINDI_NUMS[n]
    if n < 1000:
        hundreds = n // 100
        rem = n % 100
        res = _HINDI_NUMS.get(hundreds, '') + ' सौ'
        if rem > 0:
            res += ' ' + num_to_hindi(rem)
        return res
    if n < 100000:
        thousands = n // 1000
        rem = n % 1000
        res = num_to_hindi(thousands) + ' हज़ार'
        if rem > 0:
            res += ' ' + num_to_hindi(rem)
        return res
    if n < 10000000:
        lakhs = n // 100000
        rem = n % 100000
        res = num_to_hindi(lakhs) + ' लाख'
        if rem > 0:
            res += ' ' + num_to_hindi(rem)
        return res
    crores = n // 10000000
    rem = n % 10000000
    res = num_to_hindi(crores) + ' करोड़'
    if rem > 0:
        res += ' ' + num_to_hindi(rem)
    return res

def convert_digits_in_text(text: str) -> str:
    """Replaces standalone digits in Hindi text with Devanagari words for seamless TTS pronunciation."""
    def _repl(match):
        val = int(match.group(0))
        return num_to_hindi(val)
    # Replace sequences of 1-7 digits
    return re.sub(r'\b\d{1,7}\b', _repl, text)

# ──────────────────────────────────────────────────────────────────────────────
# 3. Singleton Retriever & Background Email Dispatcher
# ──────────────────────────────────────────────────────────────────────────────

try:
    retriever_instance = DocumentRetriever()
    logger.info("Hybrid DocumentRetriever pre-warmed successfully.")

    def _prewarm_canonical_embeddings():
        try:
            from app.llm_client import embed_texts, _QUERY_EMBEDDING_CACHE
            canonical = [
                'BTech CSE seat intake',
                'BTech ECE seat intake',
                'BTech DSAI seat intake',
                'BTech admission criteria and eligibility',
                'All India Quota and Chhattisgarh Domicile Quota',
                'NTPC quota seats and eligibility',
                'JoSAA and CSAB counseling process',
                'BTech tuition fees and semester academic fee',
                'Hostel and mess fee structure',
                'Caution money refund process',
                'Branch sliding CPI criteria after first year',
                'Grading system SPI CPI grade points',
                'CMIT monthly fellowship stipend amount',
                'MTech GATE eligibility and requirements',
                'PhD admission and entrance exam',
                'Campus contact address and helpline number'
            ]
            task = getattr(retriever_instance, "embedding_task_type", None) or "RETRIEVAL_DOCUMENT"
            vecs = embed_texts(canonical, task_type=task)
            for q, v in zip(canonical, vecs):
                _QUERY_EMBEDDING_CACHE[(q, task)] = v
                _QUERY_EMBEDDING_CACHE[(q, 'RETRIEVAL_DOCUMENT')] = v
                _QUERY_EMBEDDING_CACHE[(q, 'RETRIEVAL_QUERY')] = v
                _QUERY_EMBEDDING_CACHE[(q, None)] = v
            logger.info(f"✅ In-Memory Embedding Cache Pre-Warmed ({len(canonical)} canonical topics ready, task_type={task}).")
        except Exception as err:
            logger.warning(f"Notice during embedding pre-warming: {err}")

    threading.Thread(target=_prewarm_canonical_embeddings, daemon=True).start()
except Exception as e:
    logger.error(f"Failed to load DocumentRetriever: {e}")
    retriever_instance = None

def canonical_query_match(q: str) -> str:
    """Maps conversational search queries in English, Hindi, and Chhattisgarhi to pre-computed canonical queries."""
    ql = q.lower()
    is_seat = any(k in ql for k in ['seat', 'intake', 'capacity', 'सीट', 'सीटें', 'कटका सीट', 'कितनी सीट', 'सीट संख्या'])
    
    if any(k in ql for k in ['cse', 'computer science', 'कंप्यूटर साइंस', 'कम्प्यूटर', 'सीएसई', 'सीएस']) and is_seat:
        return 'BTech CSE seat intake'
    if any(k in ql for k in ['ece', 'electronics', 'इलेक्ट्रॉनिक्स', 'ईसीई', 'ईसी']) and is_seat:
        return 'BTech ECE seat intake'
    if any(k in ql for k in ['dsai', 'data science', 'आर्टिफिशियल इंटेलिजेंस', 'डीएसएआई', 'एआई']) and is_seat:
        return 'BTech DSAI seat intake'
    if is_seat:
        return 'BTech CSE seat intake'
    if any(k in ql for k in ['hostel', 'mess', 'accommodation', 'हॉस्टल', 'मेस', 'रहना', 'खाना']):
        return 'Hostel and mess fee structure'
    if any(k in ql for k in ['fee', 'tuition', 'fees', 'charges', 'फीस', 'खर्च', 'पैसा', 'रुपये', 'खर्चा']):
        return 'BTech tuition fees and semester academic fee'
    if any(k in ql for k in ['branch', 'sliding', 'change', 'ब्रांच', 'बदलना', 'स्लाइडिंग']):
        return 'Branch sliding CPI criteria after first year'
    if any(k in ql for k in ['grade', 'cpi', 'spi', 'cgpa', 'sgpa', 'grading', 'ग्रेड', 'मार्क्स', 'अंक']):
        return 'Grading system SPI CPI grade points'
    if any(k in ql for k in ['cmit', 'fellowship', 'stipend', 'वजीफा', 'छात्रवृत्ति']):
        return 'CMIT monthly fellowship stipend amount'
    if any(k in ql for k in ['mtech', 'gate', 'एमटेक', 'गेट']):
        return 'MTech GATE eligibility and requirements'
    if any(k in ql for k in ['phd', 'doctorate', 'पीएचडी']):
        return 'PhD admission and entrance exam'
    if any(k in ql for k in ['cutoff', 'cut off', 'rank', 'कटऑफ', 'रैंक']):
        return 'BTech admission criteria and eligibility'
    if any(k in ql for k in ['contact', 'address', 'helpline', 'phone', 'फोन', 'संपर्क', 'पता']):
        return 'Campus contact address and helpline number'
    return q

def direct_academic_retrieval(query: str, top_k: int = 3):
    """
    Strategy 1: Single-Hop Direct Pre-Retrieval.
    Retrieves canonical facts from pre-warmed FAISS + BM25 index in ~5ms.
    Bypasses LLM tool-calling deliberation, eliminating 2–5s of cloud latency.
    """
    if not retriever_instance or not query:
        return "", [], [], 0.0

    try:
        t0 = time.time()
        fast_cfg = retriever_instance.config.with_overrides(
            use_query_rewrite=False,
            use_rerank=False
        )
        effective_query = canonical_query_match(query)
        outcome = retriever_instance.retrieve(effective_query, config=fast_cfg)
        candidates = outcome.candidates[:top_k]
        elapsed_ms = round((time.time() - t0) * 1000, 1)

        snippets = []
        sources = []
        for i, c in enumerate(candidates, 1):
            doc_label = getattr(c, "document_label", "IIIT-NR Regulations")
            page = getattr(c, "page_label", "1")
            score = round(getattr(c, "fusion_score", 0.0), 3)
            text_snippet = getattr(c, "text", "")[:350].strip()

            snippets.append(f"[{i}] {doc_label} (Page {page}):\n{text_snippet}")
            sources.append({
                "document": doc_label,
                "page": str(page),
                "score": score,
                "title": getattr(c, "section_title", doc_label)
            })
        return "\n\n".join(snippets), sources, candidates, elapsed_ms
    except Exception as e:
        logger.warning(f"Direct academic retrieval error: {e}")
        return "", [], [], 0.0

def _send_email_worker(to_email: str, subject: str, message: str, doc_name: Optional[str] = None):
    """Background worker executing SMTP email dispatch without blocking speech or API turns."""
    try:
        if SMTP_HOST == "mock" or not SMTP_USER or not SMTP_PASSWORD:
            logger.info(f"📧 [MOCK EMAIL DISPATCH] To: {to_email} | Subject: '{subject}' | Doc: {doc_name}")
            logger.info(f"📧 [MOCK CONTENT]:\n{message[:200]}...\n[End of Mock Email]")
            return True

        msg = MIMEMultipart()
        msg["From"] = f"{EMAIL_FROM_NAME} <{SMTP_USER}>"
        msg["To"] = to_email
        msg["Subject"] = subject
        msg.attach(MIMEText(message, "plain", "utf-8"))

        server = smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=12)
        server.starttls()
        server.login(SMTP_USER, SMTP_PASSWORD)
        server.sendmail(SMTP_USER, to_email, msg.as_string())
        server.quit()
        logger.info(f"✅ Email successfully delivered via SMTP to {to_email}")
        return True
    except Exception as e:
        logger.error(f"❌ Failed to send email to {to_email}: {e}")
        return False

# ──────────────────────────────────────────────────────────────────────────────
# 4. LangGraph Agent Tools
# ──────────────────────────────────────────────────────────────────────────────

SESSION_SOURCES: Dict[str, List[Dict[str, Any]]] = {}

@tool
def search_academic_policies(query: str) -> str:
    """Searches official IIIT-NR academic documents, regulations, B.Tech curriculum, fee structures, and campus guidelines.
    Use this whenever a student or user asks about course requirements, grades, admission cutoffs, fees, branch change, holidays, or academic policies.
    """
    if not retriever_instance:
        return "Academic document index is currently unavailable."

    try:
        t0 = time.time()
        fast_cfg = retriever_instance.config.with_overrides(
            use_query_rewrite=False,
            use_rerank=False
        )
        effective_query = canonical_query_match(query)
        outcome = retriever_instance.retrieve(effective_query, config=fast_cfg)
        candidates = outcome.candidates[:4]
        elapsed_ms = round((time.time() - t0) * 1000, 1)

        if not candidates:
            return "No matching academic policy sections found in the official documents."

        snippets = []
        sources = []
        for i, c in enumerate(candidates, 1):
            doc_label = getattr(c, "document_label", "IIIT-NR Regulations")
            page = getattr(c, "page_label", "1")
            score = round(getattr(c, "fusion_score", 0.0), 3)
            text_snippet = getattr(c, "text", "")[:400].strip()
            
            snippets.append(f"[{i}] Document: {doc_label} (Page {page}, score: {score}):\n{text_snippet}")
            sources.append({
                "document": doc_label,
                "page": str(page),
                "score": score,
                "title": getattr(c, "section_title", doc_label)
            })

        # Save to global sources buffer for the turn
        SESSION_SOURCES["latest"] = sources
        logger.info(f"Retrieved {len(candidates)} candidates in {elapsed_ms}ms for: '{query}'")

        # Telemetry logging
        cid = current_call_id.get()
        if cid:
            call_logger.log_retrieval(cid, query, elapsed_ms, candidates)
            call_logger.log_tool(cid, "search_academic_policies")

        return "\n\n".join(snippets)
    except Exception as e:
        logger.error(f"Error in search_academic_policies: {e}")
        return f"Error executing academic search: {str(e)}"

@tool
def send_student_email(to_email: str, subject: str, message: str, document_title: Optional[str] = None) -> str:
    """Dispatches official academic curriculum, fees, syllabus, or advisory information to a student's email address.
    Use this when a user asks to receive or send an email with documents, guidelines, or summaries.
    """
    if not to_email or "@" not in to_email:
        return "Invalid email address provided. Please provide a valid email format."

    # Telemetry logging
    cid = current_call_id.get()
    if cid:
        call_logger.log_tool(cid, "send_student_email")

    # Execute non-blocking in background thread
    threading.Thread(
        target=_send_email_worker,
        args=(to_email, subject, message, document_title),
        daemon=True
    ).start()

    logger.info(f"Agent triggered asynchronous email dispatch to: {to_email}")
    return f"Email dispatch queued successfully for {to_email}. The document will arrive shortly."

TOOLS = [search_academic_policies, send_student_email]

# ──────────────────────────────────────────────────────────────────────────────
# 5. LangGraph StateGraph Construction
# ──────────────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

SYSTEM_PROMPT = """You are the official Academic Voice Assistant of the Dr. S. P. Mukherjee International Institute of Information Technology, Naya Raipur (IIIT-NR).

YOUR ROLES & CORE BEHAVIOR:
1. Speak as an authoritative, helpful, and courteous institute representative.
2. Trilingual Spoken Language Matching:
   - Always reply in the exact language used by the caller:
     * If the caller speaks or writes in English, reply in natural, fluent English.
     * If the caller speaks in Hindi, reply in clear, professional Hindi.
     * If the caller speaks in Chhattisgarhi (e.g. using 'जय जोहार', 'का हाल हे', 'कतका सीट हे', 'बताव'), reply warmly in authentic Chhattisgarhi.
3. Voice Persona Rules:
   - For Hindi or Chhattisgarhi responses, write all numbers in full Devanagari words (e.g., पंद्रह हज़ार रुपये, दो हज़ार चौबीस, चार दशमलव शून्य) for seamless text-to-speech pronunciation. Never write Arabic digits (like 15000, 2024, or 4.0) in Hindi or Chhattisgarhi text.
   - On the very first greeting turn, greet the user politely in their language ('Hello!', 'नमस्ते', or 'जय जोहार'). On all subsequent follow-up turns in an ongoing conversation, NEVER repeat greetings; transition directly with natural connectives like 'जी बिल्कुल,', 'हाँ,', or 'Sure,'.
   - NEVER refer to 'the documents', 'उपलब्ध दस्तावेजों के अनुसार', or 'as per the provided text'. Speak authoritatively: 'संस्थान के नियमानुसार...' or directly state the facts.
   - Keep spoken voice answers concise, clear, and direct (2 to 4 sentences).
4. Tool Usage:
   - When asked academic facts, cutoffs, syllabus, or fees, use `search_academic_policies`.
   - When asked to email or send documents to an email, use `send_student_email`.
   - If information is not available, politely and clearly state that the institute has not published this specific detail.
"""

LLM_MODEL_NAME = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
llm = ChatGoogleGenerativeAI(
    model=LLM_MODEL_NAME,
    api_key=GEMINI_API_KEY,
    temperature=0.2,
    max_retries=1,
    timeout=30.0,
    streaming=True
)
model_with_tools = llm.bind_tools(TOOLS)

def agent_node(state: AgentState):
    """The main reasoning node of the LangGraph agent."""
    messages = state["messages"]
    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
    response = model_with_tools.invoke(messages)
    return {"messages": [response]}

tool_node = ToolNode(TOOLS)

workflow = StateGraph(AgentState)
workflow.add_node("agent", agent_node)
workflow.add_node("tools", tool_node)

workflow.add_edge(START, "agent")
workflow.add_conditional_edges("agent", tools_condition)
workflow.add_edge("tools", "agent")

checkpointer = MemorySaver()
agent_graph = workflow.compile(checkpointer=checkpointer)
logger.info("LangGraph agent compiled with MemorySaver checkpointer.")

# Strategy 1 Voice Agent Graph: Single-Hop Pre-Retrieved Reasoning
# Binds send_student_email only, ensuring zero search-tool delay during speech turns
VOICE_TOOLS = [send_student_email]
voice_model_with_tools = llm.bind_tools(VOICE_TOOLS)

def voice_agent_node(state: AgentState):
    """Low-latency voice reasoning node: facts are pre-injected, zero search hops."""
    messages = state["messages"]
    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
    response = voice_model_with_tools.invoke(messages)
    return {"messages": [response]}

voice_tool_node = ToolNode(VOICE_TOOLS)

voice_workflow = StateGraph(AgentState)
voice_workflow.add_node("agent", voice_agent_node)
voice_workflow.add_node("tools", voice_tool_node)

voice_workflow.add_edge(START, "agent")
voice_workflow.add_conditional_edges("agent", tools_condition)
voice_workflow.add_edge("tools", "agent")

voice_graph = voice_workflow.compile(checkpointer=checkpointer)
logger.info("Voice LangGraph agent compiled with MemorySaver checkpointer (single-hop).")

# ──────────────────────────────────────────────────────────────────────────────
# 6. FastAPI Application & Pydantic Schemas
# ──────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="IIIT-NR Headless Academic RAG & Agent Microservice",
    description="Standalone low-latency LangGraph agent backend for conversational Q&A, voice calls, and automated email actions.",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str = Field(..., description="User query or message")
    session_id: Optional[str] = Field(None, description="Unique conversation session identifier for multi-turn memory")
    user_email: Optional[str] = Field(None, description="Optional user email for auto-dispatching documents")
    language: Optional[str] = Field("auto", description="Preferred language (en, hi, hne, auto)")

class ChatResponse(BaseModel):
    response: str
    session_id: str
    sources: List[Dict[str, Any]]
    tools_used: List[str]
    email_dispatched: bool

class VoiceTurnRequest(BaseModel):
    text: Optional[str] = Field(None, description="Recognized speech text (or send raw WAV audio in body)")
    session_id: Optional[str] = Field(None, description="Voice session ID")
    voice: Optional[str] = Field("Female", description="TTS voice gender: Female or Male")
    language: Optional[str] = Field("auto", description="Spoken language: auto, hi, hne, en")

class VoiceTurnResponse(BaseModel):
    recognized_text: str
    response_text: str
    session_id: str
    tts_session_id: str
    audio_ws_url: str
    audio_base64: Optional[str] = None
    sources: List[Dict[str, Any]]
    email_dispatched: Optional[bool] = False

class EmailTestRequest(BaseModel):
    to_email: str
    subject: str
    body: str

FRONTEND_DIR = os.path.join(CURRENT_DIR, "frontend")
if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

# ──────────────────────────────────────────────────────────────────────────────
# 7. Endpoints: Phone UI, Health, Chat, SSE Streaming, Voice Orchestration
# ──────────────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
@app.get("/call", response_class=HTMLResponse)
async def serve_phone_ui():
    """Serves the interactive realistic Phone Call UI."""
    index_file = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_file):
        with open(index_file, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h1>Phone Call UI loading...</h1>")

@app.get("/api/info")
def api_info():
    return {
        "service": "IIIT-NR Academic RAG & Agent Microservice",
        "framework": "LangGraph + FastAPI",
        "model": "Gemini 2.5 Flash",
        "retriever": "FAISS Dense + Okapi BM25 Hybrid",
        "docs_url": "/docs",
        "phone_ui_url": "/call"
    }

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "retriever_loaded": retriever_instance is not None,
        "smtp_mode": "mock" if SMTP_HOST == "mock" or not SMTP_USER else "configured",
        "tts_url": TTS_SERVICE_URL,
        "stt_url": STT_SERVICE_URL
    }

def extract_clean_text(content: Any) -> str:
    """Extracts clean text string from LangChain message content (handles str or list of parts)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
            elif hasattr(item, "text"):
                parts.append(str(item.text))
        return "".join(parts)
    return str(content)

@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    """Standard conversational endpoint with LangGraph agent, tool execution, and session memory."""
    session_id = req.session_id or f"sess_{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": session_id}}
    SESSION_SOURCES["latest"] = []

    prompt = req.message
    if req.user_email and ("email" in req.message.lower() or "भेज" in req.message):
        prompt += f" (Note: Student email address is: {req.user_email})"

    # Initialize turn telemetry
    call_id = call_logger.start_turn(
        session_id=session_id,
        input_type="text",
        endpoint="/api/chat"
    )
    current_call_id.set(call_id)
    t_llm0 = time.time()

    try:
        result = await asyncio.to_thread(
            agent_graph.invoke,
            {"messages": [HumanMessage(content=prompt)]},
            config=config
        )

        final_msg = result["messages"][-1]
        raw_answer = extract_clean_text(final_msg.content)
        
        # Ensure numbers are converted to Devanagari words if response is in Hindi/Devanagari
        if any('\u0900' <= char <= '\u097F' for char in raw_answer):
            clean_answer = convert_digits_in_text(raw_answer)
        else:
            clean_answer = raw_answer

        tools_used = []
        email_sent = False
        for m in result.get("messages", []):
            if isinstance(m, ToolMessage):
                tools_used.append(m.name)
                if m.name == "send_student_email":
                    email_sent = True

        sources = SESSION_SOURCES.get("latest", [])

        # Finalize turn telemetry
        llm_lat = (time.time() - t_llm0) * 1000
        call_logger.log_llm(call_id, clean_answer, llm_lat)
        call_logger.finish_turn(call_id, final_response=clean_answer)

        return ChatResponse(
            response=clean_answer,
            session_id=session_id,
            sources=sources,
            tools_used=list(set(tools_used)),
            email_dispatched=email_sent
        )
    except Exception as e:
        logger.error(f"Error in /api/chat: {e}", exc_info=True)
        call_logger.finish_turn(call_id, error=str(e))
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/chat/stream")
async def chat_stream_endpoint(req: ChatRequest):
    """Real-time token streaming endpoint via Server-Sent Events (SSE) with minimal Time-To-First-Token."""
    session_id = req.session_id or f"stream_{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": session_id}}
    SESSION_SOURCES["latest"] = []

    prompt = req.message
    if req.user_email and ("email" in req.message.lower() or "भेज" in req.message):
        prompt += f" (Note: Student email address is: {req.user_email})"

    async def sse_generator() -> AsyncIterator[str]:
        try:
            async for event in agent_graph.astream_events(
                {"messages": [HumanMessage(content=prompt)]},
                config=config,
                version="v2"
            ):
                kind = event["event"]
                if kind == "on_chat_model_stream":
                    chunk_content = event["data"]["chunk"].content
                    if chunk_content and isinstance(chunk_content, str):
                        data = json.dumps({"type": "token", "content": chunk_content})
                        yield f"data: {data}\n\n"

                elif kind == "on_tool_start":
                    tool_name = event.get("name", "tool")
                    data = json.dumps({"type": "tool_start", "tool": tool_name})
                    yield f"data: {data}\n\n"

                elif kind == "on_tool_end":
                    tool_name = event.get("name", "tool")
                    data = json.dumps({"type": "tool_end", "tool": tool_name})
                    yield f"data: {data}\n\n"

            # Completion frame with sources
            sources = SESSION_SOURCES.get("latest", [])
            done_payload = json.dumps({
                "type": "done",
                "session_id": session_id,
                "sources": sources
            })
            yield f"data: {done_payload}\n\n"
        except Exception as e:
            logger.error(f"Error in sse_generator: {e}")
            err_payload = json.dumps({"type": "error", "message": str(e)})
            yield f"data: {err_payload}\n\n"

    return StreamingResponse(sse_generator(), media_type="text/event-stream")

@app.post("/api/voice/turn", response_model=VoiceTurnResponse)
async def voice_turn_orchestrator(request: Request):
    """
    Ultra-low latency Voice Turn Orchestrator:
    1. Transcribes audio via STT Service (8001) if audio is supplied.
    2. Runs LangGraph Agent.
    3. Streams sentences concurrently to TTS Service (8000) for sub-800ms Time-to-First-Audio.
    4. Returns audio WebSocket stream URL for the client speaker.
    Handles both JSON bodies and multipart/form-data audio file uploads.
    """
    content_type = request.headers.get("content-type", "")
    session_id = None
    voice_gender = "Female"
    recognized_text = None
    audio_bytes = None
    tts_session_id = None

    if "application/json" in content_type:
        body = await request.json()
        recognized_text = body.get("text")
        session_id = body.get("session_id")
        voice_gender = body.get("voice", "Female")
        tts_session_id = body.get("tts_session_id")
    elif "multipart/form-data" in content_type:
        form = await request.form()
        session_id = form.get("session_id")
        voice_gender = form.get("voice", "Female")
        recognized_text = form.get("text")
        tts_session_id = form.get("tts_session_id")
        upload = form.get("audio_file")
        if upload and hasattr(upload, "read"):
            audio_bytes = await upload.read()

    session_id = session_id or f"voice_{uuid.uuid4().hex[:8]}"
    tts_session_id = tts_session_id or f"tts_{session_id}_{int(time.time())}"

    # Initialize Turn Telemetry
    call_id = call_logger.start_turn(
        session_id=session_id,
        input_type="audio_wav" if audio_bytes else "text",
        audio_bytes=len(audio_bytes or b""),
        endpoint="/api/voice/turn"
    )
    current_call_id.set(call_id)

    # Step 1: Speech-to-Text (if raw audio was submitted)
    if audio_bytes:
        t_stt0 = time.time()
        try:
            import httpx
            async with httpx.AsyncClient(timeout=10.0) as client:
                stt_res = await client.post(
                    f"{STT_SERVICE_URL}/transcribe?language=auto",
                    content=audio_bytes,
                    headers={"Content-Type": "audio/wav"}
                )
                stt_lat = (time.time() - t_stt0) * 1000
                if stt_res.status_code == 200:
                    recognized_text = stt_res.json().get("text", "").strip()
                    call_logger.log_stt(call_id, recognized_text, stt_lat, status="success")
                else:
                    call_logger.log_stt(call_id, "", stt_lat, status="failed", error=f"HTTP {stt_res.status_code}")
        except Exception as e:
            stt_lat = (time.time() - t_stt0) * 1000
            call_logger.log_stt(call_id, "", stt_lat, status="failed", error=str(e))
            logger.warning(f"Failed to reach STT server at {STT_SERVICE_URL}: {e}")
    else:
        call_logger.log_stt(call_id, recognized_text or "", 0.0, status="text_provided")

    if not recognized_text:
        call_logger.finish_turn(call_id, error="No recognized text or audio file provided.")
        raise HTTPException(status_code=400, detail="No recognized text or audio file provided.")

    logger.info(f"🎙️ Voice Turn Input: '{recognized_text}' (session: {session_id})")

    # ──────────────────────────────────────────────────────────────────────────
    # Strategy 1: Single-Hop Direct Pre-Retrieval (Executes in ~5ms)
    # Bypasses LLM tool deliberation hop, cutting 2–5s of cloud latency
    # ──────────────────────────────────────────────────────────────────────────
    t_rag0 = time.time()
    snippets_text, sources, candidates, ret_ms = direct_academic_retrieval(recognized_text, top_k=3)
    SESSION_SOURCES["latest"] = sources
    if sources:
        call_logger.log_retrieval(call_id, recognized_text, ret_ms, candidates)
        call_logger.log_tool(call_id, "direct_pre_retrieval (5ms)")

    # Construct single-hop prompt with pre-injected official facts
    if snippets_text:
        voice_prompt = (
            f"OFFICIAL INSTITUTE FACTS FOR THIS INQUIRY:\n{snippets_text}\n\n"
            f"STUDENT QUESTION: {recognized_text}\n\n"
            f"Answer directly in 2 to 3 concise spoken sentences matching the caller's spoken language "
            f"(English, Hindi, or Chhattisgarhi). For Hindi or Chhattisgarhi, write all numbers in full Devanagari words. "
            f"Never cite 'documents' or say 'according to records'; speak authoritatively. "
            f"If the caller explicitly asked to email information, call `send_student_email`."
        )
    else:
        voice_prompt = recognized_text

    # ──────────────────────────────────────────────────────────────────────────
    # Strategy 2: Ultra-Fast First-Chunk Progressive Audio Streaming
    # Fires first 4–6 words in ~800ms directly to GPU TTS over WebSocket
    # ──────────────────────────────────────────────────────────────────────────
    config = {"configurable": {"thread_id": session_id}}
    buffer = ""
    full_response = ""
    tts_sent_count = 0
    t_llm0 = time.time()

    async def send_tts_chunk(chunk_text: str):
        nonlocal tts_sent_count
        chunk_text = chunk_text.strip()
        if not chunk_text:
            return
        # Convert numbers for Hindi speech
        if any('\u0900' <= char <= '\u097F' for char in chunk_text):
            chunk_text = convert_digits_in_text(chunk_text)
        try:
            import httpx
            async with httpx.AsyncClient(timeout=5.0) as client:
                await client.post(
                    f"{TTS_SERVICE_URL}/stream_sentence",
                    json={"session_id": tts_session_id, "text": chunk_text, "voice": voice_gender}
                )
                tts_sent_count += 1
                logger.info(f"🔊 Sent TTS chunk #{tts_sent_count} ({len(chunk_text.split())} words): '{chunk_text[:50]}...'")
        except Exception as e:
            logger.warning(f"Could not forward chunk to TTS server: {e}")

    audio_b64 = None
    email_dispatched = False
    try:
        async for event in voice_graph.astream_events(
            {"messages": [HumanMessage(content=voice_prompt)]},
            config=config,
            version="v2"
        ):
            kind = event["event"]
            if kind == "on_chat_model_stream":
                raw_chunk = event["data"]["chunk"].content
                text_chunk = extract_clean_text(raw_chunk)
                if text_chunk:
                    buffer += text_chunk
                    full_response += text_chunk

                    words = buffer.split()
                    word_count = len(words)

                    if tts_sent_count == 0:
                        # Strategy 2: Ultra-Fast First-Chunk Progressive Dispatch
                        # Trigger after 4–6 words on punctuation or natural pause to achieve sub-1.0s TTFA
                        has_major = bool(re.search(r'([!?।\n])', buffer)) or ('.' in buffer and not re.search(r'(डॉ\.|Dr\.|Prof\.|Mr\.|Mrs\.|[A-Z]\.)$', buffer.strip()))
                        has_minor = bool(re.search(r'([,;:])', buffer)) and word_count >= 3
                        hit_word_cap = word_count >= 5

                        if (has_major and word_count >= 2) or has_minor or hit_word_cap:
                            m = re.search(r'([!?।\n,;:])', buffer)
                            if m:
                                split_idx = m.end()
                                chunk = buffer[:split_idx].strip()
                                buffer = buffer[split_idx:].lstrip()
                            else:
                                last_space = buffer.rfind(' ')
                                if last_space > 0:
                                    chunk = buffer[:last_space].strip()
                                    buffer = buffer[last_space:].lstrip()
                                else:
                                    chunk = buffer.strip()
                                    buffer = ""
                            if chunk:
                                await send_tts_chunk(chunk)
                    else:
                        # Subsequent chunks: Full natural sentences (avoid breaking on Dr., डॉ., initials)
                        m = re.search(r'([!?।\n]|\.\s+)', buffer)
                        if m and word_count >= 3:
                            prefix = buffer[:m.end()].strip()
                            if not re.search(r'(डॉ\.|Dr\.|Prof\.|Mr\.|Mrs\.|[A-Z]\.)$', prefix):
                                buffer = buffer[m.end():].lstrip()
                                if prefix:
                                    await send_tts_chunk(prefix)

            elif kind == "on_tool_end":
                tool_name = event.get("name", "")
                if tool_name == "send_student_email":
                    email_dispatched = True

        # Push remaining buffer to TTS
        if buffer.strip():
            await send_tts_chunk(buffer.strip())

        # Notify TTS synthesis is complete & fetch audio
        t_tts0 = time.time()
        try:
            import httpx
            async with httpx.AsyncClient(timeout=10.0) as client:
                finish_res = await client.post(
                    f"{TTS_SERVICE_URL}/stream_finish",
                    json={"session_id": tts_session_id}
                )
                if finish_res.status_code == 200:
                    audio_b64 = finish_res.json().get("audio_base64")
                    tts_lat = (time.time() - t_tts0) * 1000
                    call_logger.log_tts(call_id, tts_lat, len(audio_b64 or ""), chunks_count=tts_sent_count, status="success")
        except Exception as e:
            tts_lat = (time.time() - t_tts0) * 1000
            call_logger.log_tts(call_id, tts_lat, 0, chunks_count=tts_sent_count, status="failed", error=str(e))
            logger.warning(f"Could not finish stream on TTS server: {e}")

    except Exception as e:
        logger.error(f"Error streaming voice graph in voice orchestrator: {e}", exc_info=True)
        full_response = "संस्थान के नियमानुसार अभी इस प्रश्न का उत्तर उपलब्ध नहीं है।"
        call_logger.finish_turn(call_id, error=str(e))

    # Ensure Devanagari numbers in full_response if in Hindi
    if any('\u0900' <= char <= '\u097F' for char in full_response):
        full_response = convert_digits_in_text(full_response)

    # Log LLM & Turn Completion
    llm_lat = (time.time() - t_llm0) * 1000
    call_logger.log_llm(call_id, full_response, llm_lat)
    call_logger.finish_turn(call_id, final_response=full_response)

    sources = SESSION_SOURCES.get("latest", [])
    audio_ws_url = f"ws://127.0.0.1:8000/ws_audio/{tts_session_id}"

    return VoiceTurnResponse(
        recognized_text=recognized_text,
        response_text=full_response,
        session_id=session_id,
        tts_session_id=tts_session_id,
        audio_ws_url=audio_ws_url,
        audio_base64=audio_b64,
        sources=sources,
        email_dispatched=email_dispatched
    )

@app.post("/api/email/test")
async def test_email_endpoint(req: EmailTestRequest):
    """Test endpoint to verify SMTP delivery or view mock email formatting."""
    success = _send_email_worker(req.to_email, req.subject, req.body)
    return {
        "status": "delivered" if success else "failed",
        "to": req.to_email,
        "mode": "mock" if SMTP_HOST == "mock" or not SMTP_USER else "smtp"
    }

# ──────────────────────────────────────────────────────────────────────────────
# 7. Call Telemetry & Debugging Dashboard Endpoints
# ──────────────────────────────────────────────────────────────────────────────

@app.get("/api/logs")
async def get_call_logs(
    limit: int = Query(50, ge=1, le=200, description="Number of recent turns to return"),
    session_id: Optional[str] = Query(None, description="Optional session filter")
):
    """Returns recent conversational turns and performance telemetry in JSON."""
    return {
        "count": len(call_logger.memory_buffer),
        "limit": limit,
        "logs": call_logger.get_recent_logs(limit=limit, session_id=session_id)
    }

@app.get("/api/logs/latest")
async def get_latest_log():
    """Returns the most recent call turn log for quick CLI debugging."""
    logs = call_logger.get_recent_logs(limit=1)
    if not logs:
        return {"status": "empty", "message": "No calls logged yet."}
    return logs[0]

@app.get("/logs", response_class=HTMLResponse)
async def call_logs_dashboard():
    """Interactive Real-Time Call Telemetry & Debugging Dashboard."""
    dashboard_html = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>IIIT-NR Call Telemetry & Debug Logs</title>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-base: #090d16;
            --bg-card: rgba(18, 26, 43, 0.75);
            --border: rgba(255, 255, 255, 0.08);
            --border-hover: rgba(99, 102, 241, 0.4);
            --accent-blue: #3b82f6;
            --accent-indigo: #6366f1;
            --accent-emerald: #10b981;
            --accent-amber: #f59e0b;
            --accent-rose: #f43f5e;
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            background-color: var(--bg-base);
            background-image: radial-gradient(circle at 15% 10%, rgba(59, 130, 246, 0.08) 0%, transparent 40%),
                              radial-gradient(circle at 85% 80%, rgba(99, 102, 241, 0.06) 0%, transparent 40%);
            color: var(--text-main);
            font-family: 'Plus Jakarta Sans', sans-serif;
            padding: 28px 24px 60px;
            min-height: 100vh;
        }
        .container { max-width: 1200px; margin: 0 auto; }
        header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 24px;
            padding-bottom: 16px;
            border-bottom: 1px solid var(--border);
            flex-wrap: wrap;
            gap: 16px;
        }
        .title-group h1 {
            font-size: 24px;
            font-weight: 800;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .title-group p {
            color: var(--text-muted);
            font-size: 13px;
            margin-top: 4px;
        }
        .header-actions {
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .btn {
            background: rgba(30, 41, 59, 0.8);
            border: 1px solid var(--border);
            color: var(--text-main);
            padding: 8px 16px;
            border-radius: 8px;
            font-size: 13px;
            font-weight: 600;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            gap: 6px;
            text-decoration: none;
            transition: all 0.2s;
        }
        .btn:hover {
            border-color: var(--accent-indigo);
            background: rgba(49, 65, 96, 0.9);
        }
        .btn-primary {
            background: linear-gradient(135deg, #4f46e5, #3b82f6);
            border: none;
        }
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 14px;
            margin-bottom: 24px;
        }
        .kpi-card {
            background: var(--bg-card);
            backdrop-filter: blur(12px);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 16px;
        }
        .kpi-label {
            font-size: 11px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-muted);
        }
        .kpi-val {
            font-size: 24px;
            font-weight: 800;
            margin-top: 6px;
            font-family: 'JetBrains Mono', monospace;
        }
        .kpi-sub {
            font-size: 11px;
            color: var(--text-muted);
            margin-top: 4px;
        }
        .filter-bar {
            display: flex;
            gap: 12px;
            margin-bottom: 20px;
            align-items: center;
        }
        .search-input {
            flex: 1;
            background: var(--bg-card);
            border: 1px solid var(--border);
            padding: 10px 14px;
            border-radius: 8px;
            color: var(--text-main);
            font-size: 13px;
            font-family: inherit;
        }
        .search-input:focus {
            outline: none;
            border-color: var(--accent-blue);
        }
        .toggle-label {
            font-size: 13px;
            color: var(--text-muted);
            display: flex;
            align-items: center;
            gap: 6px;
            cursor: pointer;
        }
        .calls-list {
            display: flex;
            flex-direction: column;
            gap: 16px;
        }
        .call-card {
            background: var(--bg-card);
            backdrop-filter: blur(12px);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 20px;
            transition: all 0.25s ease;
        }
        .call-card:hover {
            border-color: var(--border-hover);
        }
        .call-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 10px;
            margin-bottom: 12px;
            padding-bottom: 10px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        }
        .call-meta {
            display: flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
        }
        .badge {
            font-size: 11px;
            font-weight: 600;
            padding: 3px 8px;
            border-radius: 6px;
            background: rgba(255, 255, 255, 0.06);
            color: var(--text-muted);
            font-family: 'JetBrains Mono', monospace;
        }
        .badge-modality {
            background: rgba(59, 130, 246, 0.15);
            color: #93c5fd;
            border: 1px solid rgba(59, 130, 246, 0.3);
        }
        .badge-success {
            background: rgba(16, 185, 129, 0.15);
            color: #6ee7b7;
            border: 1px solid rgba(16, 185, 129, 0.3);
        }
        .badge-tool {
            background: rgba(99, 102, 241, 0.15);
            color: #c7d2fe;
            border: 1px solid rgba(99, 102, 241, 0.3);
        }
        .waterfall-bar {
            display: flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
            background: rgba(0, 0, 0, 0.25);
            padding: 8px 12px;
            border-radius: 8px;
            margin: 12px 0;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
        }
        .wf-pill {
            display: inline-flex;
            align-items: center;
            gap: 4px;
        }
        .wf-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
        }
        .text-block {
            margin: 10px 0;
            line-height: 1.5;
            font-size: 14px;
        }
        .user-text {
            color: #93c5fd;
            font-weight: 500;
        }
        .bot-text {
            color: #f1f5f9;
            margin-top: 4px;
        }
        .sources-row {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin-top: 10px;
        }
        .source-pill {
            font-size: 11px;
            background: rgba(30, 41, 59, 0.9);
            border: 1px solid rgba(255, 255, 255, 0.08);
            padding: 3px 8px;
            border-radius: 6px;
            color: #94a3b8;
        }
        details {
            margin-top: 12px;
        }
        summary {
            font-size: 12px;
            color: var(--text-muted);
            cursor: pointer;
            user-select: none;
        }
        pre {
            background: #06090e;
            padding: 12px;
            border-radius: 8px;
            overflow-x: auto;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            color: #cbd5e1;
            margin-top: 8px;
            border: 1px solid rgba(255, 255, 255, 0.05);
        }
        .empty-state {
            text-align: center;
            padding: 60px 20px;
            color: var(--text-muted);
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <div class="title-group">
                <h1>📊 Call Telemetry & Debug Console</h1>
                <p>Real-time conversational turn logs, STT transcriptions, hybrid RAG retrievals, and latency waterfalls</p>
            </div>
            <div class="header-actions">
                <a href="/" class="btn">📞 Open Phone UI</a>
                <a href="/api/logs" target="_blank" class="btn">📥 JSON API</a>
                <button id="refreshBtn" class="btn btn-primary" onclick="fetchLogs()">🔄 Refresh Now</button>
            </div>
        </header>

        <!-- KPI Metrics Strip -->
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Total Calls Logged</div>
                <div id="kpiTotalCalls" class="kpi-val" style="color: #60a5fa;">0</div>
                <div class="kpi-sub">Across all sessions</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Avg Total Latency</div>
                <div id="kpiAvgTotal" class="kpi-val" style="color: #f59e0b;">0ms</div>
                <div class="kpi-sub">Speech end to audio ready</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Avg STT Latency</div>
                <div id="kpiAvgStt" class="kpi-val" style="color: #38bdf8;">0ms</div>
                <div class="kpi-sub">Faster-Whisper on GPU</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Avg RAG Hybrid Search</div>
                <div id="kpiAvgRag" class="kpi-val" style="color: #818cf8;">0ms</div>
                <div class="kpi-sub">FAISS + BM25 Fusion</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Avg TTS Audio Synth</div>
                <div id="kpiAvgTts" class="kpi-val" style="color: #34d399;">0ms</div>
                <div class="kpi-sub">Coqui VITS synthesis</div>
            </div>
        </div>

        <!-- Filter & Search Bar -->
        <div class="filter-bar">
            <input type="text" id="filterInput" class="search-input" placeholder="Filter by question, recognized speech, or session ID..." oninput="renderLogs()">
            <label class="toggle-label">
                <input type="checkbox" id="autoRefresh" checked> Auto-refresh (3s)
            </label>
        </div>

        <!-- Calls Stream Container -->
        <div id="callsList" class="calls-list">
            <div class="empty-state">Loading call telemetry logs...</div>
        </div>
    </div>

    <script>
        let allLogs = [];

        async function fetchLogs() {
            try {
                const res = await fetch('/api/logs?limit=100');
                if (!res.ok) throw new Error("Status " + res.status);
                const data = await res.json();
                allLogs = data.logs || [];
                updateKpis(allLogs);
                renderLogs();
            } catch(e) {
                console.error("Failed to load call logs:", e);
            }
        }

        function updateKpis(logs) {
            document.getElementById('kpiTotalCalls').innerText = logs.length;
            if (!logs.length) return;

            let sumTotal = 0, sumStt = 0, sumRag = 0, sumTts = 0;
            let countStt = 0, countRag = 0, countTts = 0;

            logs.forEach(l => {
                sumTotal += l.total_turn_latency_ms || 0;
                if (l.stt && l.stt.latency_ms > 0) { sumStt += l.stt.latency_ms; countStt++; }
                if (l.retrieval && l.retrieval.latency_ms > 0) { sumRag += l.retrieval.latency_ms; countRag++; }
                if (l.tts && l.tts.latency_ms > 0) { sumTts += l.tts.latency_ms; countTts++; }
            });

            document.getElementById('kpiAvgTotal').innerText = Math.round(sumTotal / logs.length) + "ms";
            document.getElementById('kpiAvgStt').innerText = (countStt ? Math.round(sumStt / countStt) : 0) + "ms";
            document.getElementById('kpiAvgRag').innerText = (countRag ? Math.round(sumRag / countRag) : 0) + "ms";
            document.getElementById('kpiAvgTts').innerText = (countTts ? Math.round(sumTts / countTts) : 0) + "ms";
        }

        function renderLogs() {
            const query = (document.getElementById('filterInput').value || "").toLowerCase();
            const container = document.getElementById('callsList');
            
            const filtered = allLogs.filter(l => {
                if (!query) return true;
                const hay = [
                    l.session_id,
                    l.call_id,
                    l.stt?.recognized_text,
                    l.llm?.response_text,
                    l.retrieval?.query,
                    ...(l.tools_used || [])
                ].join(" ").toLowerCase();
                return hay.includes(query);
            });

            if (!filtered.length) {
                container.innerHTML = '<div class="empty-state">No call logs matching the filter. Make a call on the phone UI to see telemetry here.</div>';
                return;
            }

            container.innerHTML = filtered.map(turn => {
                const isVoice = turn.input_type === "audio_wav";
                const userSpeech = turn.stt?.recognized_text || "(Audio input)";
                const botAnswer = turn.llm?.response_text || turn.error || "(No answer)";
                const sources = turn.retrieval?.top_sources || [];
                const tools = turn.tools_used || [];

                return `
                <div class="call-card">
                    <div class="call-header">
                        <div class="call-meta">
                            <span class="badge ${isVoice ? 'badge-modality' : ''}">${isVoice ? '🎙️ VOICE TURN' : '⌨️ TEXT TURN'}</span>
                            <span class="badge badge-success">✓ ${turn.status.toUpperCase()}</span>
                            <span class="badge">SESSION: ${turn.session_id}</span>
                            <span class="badge">${new Date(turn.timestamp).toLocaleTimeString()}</span>
                            ${turn.email_dispatched ? '<span class="badge badge-tool">📧 EMAIL SENT</span>' : ''}
                        </div>
                        <div style="font-family: 'JetBrains Mono', monospace; font-size: 13px; font-weight: 700; color: #f59e0b;">
                            ⚡ ${turn.total_turn_latency_ms} ms
                        </div>
                    </div>

                    <!-- Waterfall Latency Bar -->
                    <div class="waterfall-bar">
                        <span class="wf-pill"><span class="wf-dot" style="background:#38bdf8;"></span> STT: <b>${turn.stt?.latency_ms || 0}ms</b></span>
                        <span style="color:rgba(255,255,255,0.2);">→</span>
                        <span class="wf-pill"><span class="wf-dot" style="background:#818cf8;"></span> RAG: <b>${turn.retrieval?.latency_ms || 0}ms</b></span>
                        <span style="color:rgba(255,255,255,0.2);">→</span>
                        <span class="wf-pill"><span class="wf-dot" style="background:#c084fc;"></span> LLM: <b>${turn.llm?.latency_ms || 0}ms</b></span>
                        <span style="color:rgba(255,255,255,0.2);">→</span>
                        <span class="wf-pill"><span class="wf-dot" style="background:#34d399;"></span> TTS: <b>${turn.tts?.latency_ms || 0}ms</b></span>
                        <span style="color:rgba(255,255,255,0.2);">|</span>
                        <span>Total: <b style="color:#f59e0b;">${turn.total_turn_latency_ms}ms</b></span>
                    </div>

                    <!-- Conversation Text -->
                    <div class="text-block">
                        <div class="user-text">🗣️ <b>User Spoke:</b> "${escapeHtml(userSpeech)}"</div>
                        <div class="bot-text">🎓 <b>Assistant:</b> "${escapeHtml(botAnswer)}"</div>
                    </div>

                    <!-- Tools & Citations -->
                    ${tools.length ? `
                    <div style="margin-top: 8px; font-size: 12px; display: flex; align-items: center; gap: 6px;">
                        <span style="color: var(--text-muted);">Tools Executed:</span>
                        ${tools.map(t => `<span class="badge badge-tool">${t}</span>`).join('')}
                    </div>` : ''}

                    ${sources.length ? `
                    <div class="sources-row">
                        <span style="font-size: 11px; color: var(--text-muted); align-self: center;">Top Sources:</span>
                        ${sources.map(s => `<span class="source-pill">📄 ${s.document} (p.${s.page}, score: ${s.score})</span>`).join('')}
                    </div>` : ''}

                    <!-- Expandable Debug JSON -->
                    <details>
                        <summary>🔍 Inspect Full Turn Telemetry (JSON)</summary>
                        <pre>${escapeHtml(JSON.stringify(turn, null, 2))}</pre>
                    </details>
                </div>
                `;
            }).join('');
        }

        function escapeHtml(str) {
            return (str || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
        }

        // Initial fetch
        fetchLogs();

        // Auto-refresh interval (every 3 seconds)
        setInterval(() => {
            if (document.getElementById('autoRefresh').checked) {
                fetchLogs();
            }
        }, 3000);
    </script>
</body>
</html>
"""
    return HTMLResponse(content=dashboard_html)

# ──────────────────────────────────────────────────────────────────────────────
# 8. Service Entrypoint
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    logger.info(f"🚀 Starting IIIT-NR RAG & LangGraph Microservice on port {SERVICE_PORT}...")
    uvicorn.run(
        "rag_service:app",
        host="0.0.0.0",
        port=SERVICE_PORT,
        reload=False
    )
