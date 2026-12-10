"""
tests/test_phone_call_backend.py — Comprehensive Integration Tests
Validates the LangGraph Agent, Phone Call UI, SSE Streaming, Tool Calling, and Voice Orchestrator.
"""

import pytest
from fastapi.testclient import TestClient
import rag_service

@pytest.fixture(scope="module")
def client():
    return TestClient(rag_service.app)

def test_phone_ui_served(client):
    """Verifies that the Phone Call UI is served at / and /call."""
    res_root = client.get("/")
    assert res_root.status_code == 200
    assert "IIIT-NR Academic Helpline" in res_root.text
    assert "waveformCanvas" in res_root.text
    assert "acceptCallBtn" in res_root.text

    res_call = client.get("/call")
    assert res_call.status_code == 200
    assert res_call.text == res_root.text

def test_health_and_info(client):
    """Verifies service health, FAISS retriever readiness, and API metadata."""
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert data["retriever_loaded"] is True
    assert "tts_url" in data
    assert "stt_url" in data

    res_info = client.get("/api/info")
    assert res_info.status_code == 200
    assert res_info.json()["phone_ui_url"] == "/call"

def test_agent_academic_search_tool(client):
    """Verifies that academic inquiries trigger the hybrid FAISS/BM25 search tool."""
    res = client.post("/api/chat", json={
        "message": "What is the tuition fee for BTech CSE at IIIT-NR? Answer in 1 short sentence.",
        "session_id": "test_academic_1"
    })
    assert res.status_code == 200
    data = res.json()
    assert "response" in data
    assert len(data["response"]) > 0
    assert "search_academic_policies" in data["tools_used"]
    assert len(data["sources"]) > 0
    assert data["email_dispatched"] is False

def test_agent_email_tool_dispatch(client):
    """Verifies that email requests trigger the asynchronous email tool and return instant voice confirmation."""
    res = client.post("/api/chat", json={
        "message": "Please send the B.Tech CSE syllabus to my email student@iiitnr.edu.in",
        "session_id": "test_email_1"
    })
    assert res.status_code == 200
    data = res.json()
    assert data["email_dispatched"] is True
    assert "send_student_email" in data["tools_used"]
    # Verify natural, polite voice confirmation
    assert any(w in data["response"].lower() for w in ["email", "ईमेल", "भेज", "sent", "dispatched"])

def test_multiturn_session_memory(client):
    """Verifies that LangGraph MemorySaver retains conversational context across turns."""
    session_id = "test_memory_thread_99"
    
    # Turn 1: Introduce topic
    res1 = client.post("/api/chat", json={
        "message": "Tell me about B.Tech CSE at IIIT-NR in 1 sentence.",
        "session_id": session_id
    })
    assert res1.status_code == 200

    # Turn 2: Referential pronoun question ("What are its fees?")
    res2 = client.post("/api/chat", json={
        "message": "What is its annual tuition fee?",
        "session_id": session_id
    })
    assert res2.status_code == 200
    # Should answer regarding CSE without asking "which branch?"
    assert len(res2.json()["response"]) > 0

def test_sse_streaming_endpoint(client):
    """Verifies that /api/chat/stream delivers real-time Server-Sent Events."""
    with client.stream("POST", "/api/chat/stream", json={"message": "What are the branches offered at IIIT-NR?"}) as response:
        assert response.status_code == 200
        assert "text/event-stream" in response.headers.get("content-type", "")
        lines = [line for line in response.iter_lines() if line.startswith("data: ")]
        assert len(lines) > 0
        # Verify done event frame arrives
        last_frame = lines[-1]
        assert '"type": "done"' in last_frame

def test_voice_turn_orchestrator(client):
    """Verifies /api/voice/turn returns the text transcript, sources, and TTS audio WebSocket URL."""
    res = client.post("/api/voice/turn", json={
        "text": "What is the grading system at IIIT-NR?",
        "session_id": "voice_test_01",
        "voice": "Female"
    })
    assert res.status_code == 200
    data = res.json()
    assert data["recognized_text"] == "What is the grading system at IIIT-NR?"
    assert len(data["response_text"]) > 0
    assert "ws://127.0.0.1:8000/ws_audio/" in data["audio_ws_url"]
    assert "tts_session_id" in data

def test_call_logging_and_dashboard(client):
    """Verifies that call turns are logged to /api/logs and the HTML dashboard loads."""
    # 1. Dashboard loads
    res_dash = client.get("/logs")
    assert res_dash.status_code == 200
    assert "Call Telemetry & Debug Console" in res_dash.text

    # 2. Logs API returns recorded turns
    res_api = client.get("/api/logs?limit=10")
    assert res_api.status_code == 200
    data = res_api.json()
    assert "logs" in data
    assert "count" in data

    # 3. Latest log API
    res_latest = client.get("/api/logs/latest")
    assert res_latest.status_code == 200

