# -*- coding: utf-8 -*-
"""Embedding client: OpenAI-compatible embeddings API with deterministic local fallback."""
from __future__ import annotations

import hashlib
import math
import re
from typing import Iterable, List

import httpx

from ..config import settings

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_WORD_RE = re.compile(r"[a-zA-Z0-9]+")


def tokenize(text: str) -> List[str]:
    """Chinese char bigrams + unigrams and lowercase ASCII words."""
    text = (text or "").lower()
    tokens: List[str] = []
    tokens.extend(_WORD_RE.findall(text))
    cjk_runs = re.findall(r"[\u4e00-\u9fff]+", text)
    for run in cjk_runs:
        chars = list(run)
        tokens.extend(chars)
        tokens.extend("".join(chars[i:i + 2]) for i in range(len(chars) - 1))
    return tokens


def hash_embed(text: str, dim: int | None = None) -> List[float]:
    """Deterministic feature-hashing embedding used when no API key is configured."""
    dim = dim or settings.embedding_dim
    vec = [0.0] * dim
    for token in tokenize(text):
        digest = hashlib.md5(token.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[idx] += sign * (1.0 + 0.01 * len(token))
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [round(x / norm, 6) for x in vec]


class EmbeddingClient:
    def __init__(self) -> None:
        self.model = settings.embedding_model
        self.dim = settings.embedding_dim
        self.use_api = settings.embedding_api_enabled and bool(settings.llm_api_key)

    @property
    def backend_name(self) -> str:
        return f"api:{self.model}" if self.use_api else f"local:hash-ngram-{self.dim}"

    def embed(self, texts: Iterable[str]) -> List[List[float]]:
        items = [str(t or "") for t in texts]
        if not items:
            return []
        if self.use_api:
            try:
                headers = {"Authorization": f"Bearer {settings.llm_api_key}", "Content-Type": "application/json"}
                payload = {"model": self.model, "input": items}
                with httpx.Client(timeout=settings.llm_timeout) as client:
                    resp = client.post(f"{settings.llm_base_url}/embeddings", headers=headers, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                vectors = [row["embedding"] for row in sorted(data["data"], key=lambda r: r.get("index", 0))]
                if len(vectors) == len(items):
                    return [[float(x) for x in v] for v in vectors]
            except Exception:
                # graceful degradation to local embeddings
                pass
        return [hash_embed(t, self.dim) for t in items]

    def embed_one(self, text: str) -> List[float]:
        return self.embed([text])[0]


embedding_client = EmbeddingClient()