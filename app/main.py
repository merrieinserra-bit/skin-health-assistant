# -*- coding: utf-8 -*-
"""FastAPI entry point for the skin health assistant."""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent import AgentResponse, get_agent
from .config import ROOT_DIR, settings
from .logging_utils import get_trace, recent_traces
from .rag.pipeline import build_index, ensure_index, load_manifest
from .rag.retriever import reset_retriever
from .tools import TOOL_SCHEMAS

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    await asyncio.to_thread(ensure_index)
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    conversation_id: Optional[str] = None
    profile: Optional[Dict[str, Any]] = None


def _sse(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _split_for_stream(text: str, size: int = 48):
    for i in range(0, len(text), size):
        yield text[i:i + size]


@app.get("/", include_in_schema=False)
def index():
    file = STATIC_DIR / "index.html"
    if not file.is_file():
        return JSONResponse({"message": "frontend not built"}, status_code=200)
    return FileResponse(file)


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/api/v1/health")
def health():
    manifest = load_manifest()
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "prompt_version": settings.prompt_version,
        "llm_enabled": settings.llm_enabled,
        "embedding_backend": manifest.get("embedding_backend"),
        "vector_store": manifest.get("vector_store"),
        "document_count": manifest.get("document_count"),
        "faq_count": manifest.get("faq_count"),
        "chunk_count": manifest.get("chunk_count"),
        "total_chars": manifest.get("total_chars"),
    }


@app.get("/api/v1/kb/stats")
def kb_stats():
    return load_manifest()


@app.get("/api/v1/tools")
def tools():
    return {"tools": TOOL_SCHEMAS}


@app.post("/api/v1/kb/reindex")
def kb_reindex():
    manifest = build_index(force=True)
    reset_retriever()
    return {"status": "ok", "manifest": manifest}


@app.get("/api/v1/trace/{trace_id}")
def trace(trace_id: str):
    item = get_trace(trace_id)
    if not item:
        raise HTTPException(status_code=404, detail="trace not found")
    return item


@app.get("/api/v1/traces")
def traces(limit: int = 20):
    return {"items": recent_traces(min(max(limit, 1), 100))}


@app.post("/api/v1/chat/sync")
def chat_sync(req: ChatRequest):
    response: AgentResponse = get_agent().run(req.message, req.conversation_id, req.profile)
    return {
        "trace_id": response.trace_id,
        "answer": response.answer,
        "citations": response.citations,
        "intent": response.intent,
        "intent_confidence": response.intent_confidence,
        "intent_reason": response.intent_reason,
        "tool_calls": response.tool_calls,
        "flagged": response.flagged,
        "prompt_version": settings.prompt_version,
    }


@app.post("/api/v1/chat")
async def chat(req: ChatRequest):
    def work():
        return get_agent().run(req.message, req.conversation_id, req.profile)

    async def event_stream():
        try:
            response: AgentResponse = await asyncio.to_thread(work)
            for piece in _split_for_stream(response.answer):
                yield _sse("delta", {"delta": piece})
                await asyncio.sleep(0.01)
            yield _sse("meta", {
                "trace_id": response.trace_id,
                "intent": response.intent,
                "intent_confidence": response.intent_confidence,
                "intent_reason": response.intent_reason,
                "citations": response.citations,
                "tool_calls": [
                    {"name": t.get("name"), "args": t.get("args"), "status": t.get("status")}
                    for t in response.tool_calls
                ],
                "flagged": response.flagged,
                "prompt_version": settings.prompt_version,
                "model": settings.llm_model if settings.llm_enabled else "offline-rule-composer",
            })
            yield _sse("done", {"trace_id": response.trace_id})
        except Exception as exc:
            yield _sse("error", {"message": f"服务暂时不可用：{type(exc).__name__}"})
            yield _sse("done", {"trace_id": ""})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )