# -*- coding: utf-8 -*-
"""Application configuration loaded from environment variables / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
PROMPTS_DIR = ROOT_DIR / "prompts"
DATA_DIR = ROOT_DIR / "data"
KB_DIR = DATA_DIR / "knowledge_base"
FAQ_FILE = DATA_DIR / "faq" / "faq.json"
INDEX_DIR = DATA_DIR / "index"
EVAL_DIR = DATA_DIR / "eval"
REPORT_DIR = ROOT_DIR / "reports"
LOG_DIR = ROOT_DIR / "logs"


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (no external dependency). Existing env vars win."""
    if not path.is_file():
        return
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except OSError:
        pass


_load_dotenv(ROOT_DIR / ".env")


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    app_name: str = "皮肤健康咨询助手"
    app_version: str = "1.0.0"
    prompt_version: str = "v1.0"

    # Model service (OpenAI-compatible)
    llm_mode: str = field(default_factory=lambda: os.getenv("LLM_MODE", "auto").lower())
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", ""))
    llm_base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/"))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "gpt-4o-mini"))
    llm_timeout: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT", "30")))

    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "bge-small-zh-v1.5"))
    embedding_mode: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODE", "auto").lower())
    embedding_dim: int = field(default_factory=lambda: int(os.getenv("EMBEDDING_DIM", "512")))

    # Vector store
    vector_store: str = field(default_factory=lambda: os.getenv("VECTOR_STORE", "auto").lower())
    chroma_host: str = field(default_factory=lambda: os.getenv("CHROMA_HOST", "chroma"))
    chroma_port: int = field(default_factory=lambda: int(os.getenv("CHROMA_PORT", "8000")))
    chroma_collection: str = field(default_factory=lambda: os.getenv("CHROMA_COLLECTION", "skin_kb"))

    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "8")))
    recall_k: int = field(default_factory=lambda: int(os.getenv("RECALL_K", "50")))
    vector_threshold: float = field(default_factory=lambda: float(os.getenv("VECTOR_THRESHOLD", "0.30")))
    hybrid_threshold: float = field(default_factory=lambda: float(os.getenv("HYBRID_THRESHOLD", "0.55")))
    rerank_threshold: float = field(default_factory=lambda: float(os.getenv("RERANK_THRESHOLD", "0.35")))
    rerank_enabled: bool = field(default_factory=lambda: _bool("RERANK_ENABLED", True))
    auto_build_kb: bool = field(default_factory=lambda: _bool("AUTO_BUILD_KB", True))

    @property
    def llm_enabled(self) -> bool:
        return self.llm_mode == "on" or (self.llm_mode == "auto" and bool(self.llm_api_key))

    @property
    def embedding_api_enabled(self) -> bool:
        if self.embedding_mode == "hash":
            return False
        if self.embedding_mode == "api":
            return True
        return bool(self.llm_api_key)


settings = Settings()