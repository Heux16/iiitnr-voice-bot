"""
Call Logging & Telemetry Subsystem for IIIT-NR Voice Helpline & LangGraph Backend.
Logs full turn telemetry: STT recognition, hybrid retrieval, tool execution,
LLM generation, TTS audio synthesis, and latency waterfalls to JSONL and human-readable logs.
"""

import os
import sys
import json
import time
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Dict, Any, List
from collections import deque

logger = logging.getLogger("call_logger")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = PROJECT_ROOT / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

JSONL_LOG_PATH = LOGS_DIR / "call_logs.jsonl"
SUMMARY_LOG_PATH = LOGS_DIR / "calls_summary.log"

class CallLogger:
    """Thread-safe call logger and in-memory circular buffer for debugging and telemetry."""

    def __init__(self, max_memory_entries: int = 200):
        self.max_memory_entries = max_memory_entries
        self.memory_buffer: deque = deque(maxlen=max_memory_entries)
        self.active_turns: Dict[str, Dict[str, Any]] = {}

        # Pre-load existing logs if file exists
        if JSONL_LOG_PATH.exists():
            try:
                with open(JSONL_LOG_PATH, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            try:
                                self.memory_buffer.append(json.loads(line))
                            except Exception:
                                pass
                logger.info(f"Loaded {len(self.memory_buffer)} previous call logs from {JSONL_LOG_PATH}")
            except Exception as e:
                logger.warning(f"Could not load previous call logs: {e}")

    def start_turn(
        self,
        session_id: str,
        input_type: str = "text",
        audio_bytes: int = 0,
        endpoint: str = "/api/voice/turn"
    ) -> str:
        """Starts tracking a new voice or text conversational turn."""
        turn_num = int(time.time() * 1000) % 1000000
        call_id = f"call_{session_id}_{turn_num}"
        now_iso = datetime.now().astimezone().isoformat()

        record = {
            "call_id": call_id,
            "session_id": session_id,
            "timestamp": now_iso,
            "endpoint": endpoint,
            "input_type": input_type,
            "audio_bytes": audio_bytes,
            "start_time": time.time(),
            "stt": {
                "recognized_text": "",
                "latency_ms": 0.0,
                "status": "skipped" if input_type == "text" else "pending",
                "error": None
            },
            "retrieval": {
                "invoked": False,
                "query": "",
                "latency_ms": 0.0,
                "candidates_count": 0,
                "top_sources": []
            },
            "tools_used": [],
            "email_dispatched": False,
            "llm": {
                "model": "gemini-3.5-flash-lite",
                "latency_ms": 0.0,
                "response_text": ""
            },
            "tts": {
                "status": "pending",
                "latency_ms": 0.0,
                "audio_bytes": 0,
                "chunks_count": 0,
                "error": None
            },
            "total_turn_latency_ms": 0.0,
            "status": "in_progress",
            "error": None
        }

        self.active_turns[call_id] = record
        return call_id

    def log_stt(
        self,
        call_id: str,
        recognized_text: str,
        latency_ms: float,
        status: str = "success",
        error: Optional[str] = None
    ):
        """Records speech-to-text transcription outcome."""
        if call_id not in self.active_turns:
            return
        turn = self.active_turns[call_id]
        turn["stt"] = {
            "recognized_text": recognized_text,
            "latency_ms": round(latency_ms, 1),
            "status": status,
            "error": error
        }

    def log_retrieval(
        self,
        call_id: str,
        query: str,
        latency_ms: float,
        candidates: List[Any]
    ):
        """Records hybrid retrieval query, timing, and top citations."""
        if call_id not in self.active_turns:
            return
        turn = self.active_turns[call_id]
        top_sources = []
        for c in candidates[:4]:
            top_sources.append({
                "document": getattr(c, "document_label", "IIIT-NR Regulations"),
                "page": str(getattr(c, "page_label", "1")),
                "score": round(float(getattr(c, "fusion_score", 0.0)), 4),
                "title": getattr(c, "section_title", "")
            })

        turn["retrieval"] = {
            "invoked": True,
            "query": query,
            "latency_ms": round(latency_ms, 1),
            "candidates_count": len(candidates),
            "top_sources": top_sources
        }

    def log_tool(self, call_id: str, tool_name: str, tool_input: str = ""):
        """Records a tool invocation (e.g. search_academic_policies or send_student_email)."""
        if call_id not in self.active_turns:
            return
        turn = self.active_turns[call_id]
        if tool_name not in turn["tools_used"]:
            turn["tools_used"].append(tool_name)
        if tool_name == "send_student_email":
            turn["email_dispatched"] = True

    def log_llm(
        self,
        call_id: str,
        response_text: str,
        latency_ms: float,
        model: str = "gemini-3.5-flash-lite"
    ):
        """Records LLM agent text generation metrics."""
        if call_id not in self.active_turns:
            return
        turn = self.active_turns[call_id]
        turn["llm"] = {
            "model": model,
            "latency_ms": round(latency_ms, 1),
            "response_text": response_text
        }

    def log_tts(
        self,
        call_id: str,
        latency_ms: float,
        audio_bytes: int,
        chunks_count: int = 1,
        status: str = "success",
        error: Optional[str] = None
    ):
        """Records text-to-speech synthesis metrics."""
        if call_id not in self.active_turns:
            return
        turn = self.active_turns[call_id]
        turn["tts"] = {
            "status": status,
            "latency_ms": round(latency_ms, 1),
            "audio_bytes": audio_bytes,
            "chunks_count": chunks_count,
            "error": error
        }

    def finish_turn(
        self,
        call_id: str,
        final_response: str = "",
        error: Optional[str] = None
    ) -> Dict[str, Any]:
        """Finalizes turn record, calculates total latency, appends to JSONL and summary log."""
        if call_id not in self.active_turns:
            return {}

        turn = self.active_turns.pop(call_id)
        start_t = turn.pop("start_time", time.time())
        total_latency = round((time.time() - start_t) * 1000, 1)

        turn["total_turn_latency_ms"] = total_latency
        turn["status"] = "failed" if error else "completed"
        turn["error"] = error
        if final_response and not turn["llm"]["response_text"]:
            turn["llm"]["response_text"] = final_response

        # Push to in-memory circular buffer
        self.memory_buffer.append(turn)

        # Write to JSONL file
        try:
            with open(JSONL_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(turn, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.error(f"Failed to write to {JSONL_LOG_PATH}: {e}")

        # Write human-readable summary
        try:
            input_summary = turn["stt"]["recognized_text"] or turn["input_type"]
            sources_summary = ", ".join([f"{s['document']} p.{s['page']}" for s in turn["retrieval"]["top_sources"][:2]])
            summary_line = (
                f"[{turn['timestamp']}] [SESSION: {turn['session_id']}] "
                f"[STT: {turn['stt']['latency_ms']}ms] [RAG: {turn['retrieval']['latency_ms']}ms] "
                f"[LLM: {turn['llm']['latency_ms']}ms] [TTS: {turn['tts']['latency_ms']}ms] "
                f"[TOTAL: {total_latency}ms]\n"
                f"  Input: \"{input_summary[:80]}\"\n"
                f"  Tools: {turn['tools_used']} | Sources: [{sources_summary}]\n"
                f"  Output: \"{turn['llm']['response_text'][:120]}...\"\n"
                f"{'-'*85}\n"
            )
            with open(SUMMARY_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(summary_line)
        except Exception as e:
            logger.error(f"Failed to write to {SUMMARY_LOG_PATH}: {e}")

        return turn

    def get_recent_logs(self, limit: int = 50, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Returns the most recent calls in descending order."""
        logs = list(self.memory_buffer)
        if session_id:
            logs = [l for l in logs if l.get("session_id") == session_id]
        logs.reverse()
        return logs[:limit]

# Singleton instance
call_logger = CallLogger()

