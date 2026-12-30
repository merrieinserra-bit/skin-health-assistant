# -*- coding: utf-8 -*-
import json

from fastapi.testclient import TestClient

from app.main import app


def test_health_and_stats():
    with TestClient(app) as client:
        r = client.get("/api/v1/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["document_count"] >= 30
        assert body["faq_count"] >= 100

        stats = client.get("/api/v1/kb/stats").json()
        assert stats["total_chars"] >= 10000

        tools = client.get("/api/v1/tools").json()["tools"]
        names = {t["function"]["name"] for t in tools}
        assert {"rag_search", "symptom_advice", "care_plan_search", "follow_up_reminder", "ask_user"} <= names


def test_chat_sync_and_trace():
    with TestClient(app) as client:
        r = client.post("/api/v1/chat/sync", json={"message": "最近脸上总是冒痘，怎么办？", "conversation_id": "test-conv"})
        assert r.status_code == 200
        body = r.json()
        assert body["trace_id"]
        assert "[1]" in body["answer"]
        assert body["citations"]
        trace = client.get(f"/api/v1/trace/{body['trace_id']}")
        assert trace.status_code == 200
        t = trace.json()
        assert t["intent"] == "工具调用"
        assert t["tool_calls"]
        assert t["retrieval"] is not None


def test_chat_sse_stream():
    with TestClient(app) as client:
        with client.stream("POST", "/api/v1/chat", json={"message": "孩子身上起了红疹还有点发烧", "conversation_id": "test-sse"}) as r:
            assert r.status_code == 200
            text = "".join(r.iter_text())
        assert "event: delta" in text
        assert "event: meta" in text
        assert "event: done" in text
        meta_line = [ln for ln in text.splitlines() if ln.startswith("data: ") and "trace_id" in ln and "citations" in ln]
        assert meta_line
        meta = json.loads(meta_line[-1][6:])
        assert meta["flagged"] is True


def test_frontend_available():
    with TestClient(app) as client:
        r = client.get("/")
        assert r.status_code == 200
        assert "皮肤健康咨询助手" in r.text
        assert "免责声明" in r.text