# -*- coding: utf-8 -*-
"""Structured trace logging with simple PII masking."""
from __future__ import annotations

import json
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from .config import LOG_DIR

TRACE_FILE = LOG_DIR / "traces.jsonl"
_LOG_LOCK = threading.Lock()
_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_ID_RE = re.compile(r"(?<![0-9A-Za-z])\d{17}[\dXx](?![0-9A-Za-z])")


def new_trace_id() -> str:
    return uuid.uuid4().hex[:16]


def mask_pii(text: str) -> str:
    if not text:
        return text
    text = _PHONE_RE.sub("****", text)
    text = _ID_RE.sub("**************", text)
    return text


def _sanitize(obj):
    if isinstance(obj, str):
        return mask_pii(obj)
    if isinstance(obj, list):
        return [_sanitize(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    return obj


def write_trace(trace: Dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    record = _sanitize(trace)
    record.setdefault("created_at", datetime.now(timezone.utc).isoformat())
    line = json.dumps(record, ensure_ascii=False)
    with _LOG_LOCK:
        with TRACE_FILE.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def get_trace(trace_id: str) -> Optional[Dict]:
    if not TRACE_FILE.is_file():
        return None
    found = None
    try:
        with TRACE_FILE.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except Exception:
                    continue
                if item.get("trace_id") == trace_id:
                    found = item
    except OSError:
        return None
    return found


def recent_traces(limit: int = 20) -> List[Dict]:
    if not TRACE_FILE.is_file():
        return []
    lines = TRACE_FILE.read_text(encoding="utf-8", errors="ignore").splitlines()[-limit:]
    out: List[Dict] = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return list(reversed(out))