# -*- coding: utf-8 -*-
"""Vector store backends: Chroma (HTTP) with JSON fallback for offline development."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..config import INDEX_DIR, settings

VECTOR_FILE = INDEX_DIR / "vectors.json"


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class JsonVectorStore:
    name = "json-fallback"

    def __init__(self, path: Path = VECTOR_FILE) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._data = {"ids": [], "embeddings": [], "metadatas": []}
        if self.path.is_file():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                self._data = {"ids": [], "embeddings": [], "metadatas": []}

    def replace_all(self, ids: List[str], embeddings: List[List[float]], metadatas: List[Dict]) -> None:
        self._data = {"ids": ids, "embeddings": embeddings, "metadatas": metadatas}
        self.path.write_text(json.dumps(self._data, ensure_ascii=False), encoding="utf-8")

    def query(self, vector: List[float], top_k: int = 50, where: Optional[Dict] = None) -> List[Tuple[str, float, Dict]]:
        results: List[Tuple[str, float, Dict]] = []
        for idx, (cid, emb, meta) in enumerate(zip(self._data.get("ids", []), self._data.get("embeddings", []), self._data.get("metadatas", []))):
            if where:
                if any(str(meta.get(k)) != str(v) for k, v in where.items()):
                    continue
            results.append((cid, _cosine(vector, emb), meta or {}))
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def count(self) -> int:
        return len(self._data.get("ids", []))


class ChromaVectorStore:
    name = "chroma"

    def __init__(self) -> None:
        import chromadb  # type: ignore

        self.client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port, ssl=False)
        self.client.heartbeat()
        self.collection = self.client.get_or_create_collection(
            name=settings.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )
        self.name = f"chroma:{settings.chroma_host}:{settings.chroma_port}/{settings.chroma_collection}"

    def replace_all(self, ids: List[str], embeddings: List[List[float]], metadatas: List[Dict]) -> None:
        # Drop stale vectors from a previous index build, then recreate the collection.
        try:
            self.client.delete_collection(settings.chroma_collection)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=settings.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )
        batch = 100
        for i in range(0, len(ids), batch):
            self.collection.add(
                ids=ids[i:i + batch],
                embeddings=embeddings[i:i + batch],
                metadatas=[_clean_meta(m) for m in metadatas[i:i + batch]],
            )

    def query(self, vector: List[float], top_k: int = 50, where: Optional[Dict] = None) -> List[Tuple[str, float, Dict]]:
        try:
            res = self.collection.query(
                query_embeddings=[vector],
                n_results=min(top_k, max(1, self.collection.count())),
                where=where or None,
                include=["metadatas", "distances"],
            )
        except Exception:
            return []
        ids = (res.get("ids") or [[]])[0]
        distances = (res.get("distances") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        out: List[Tuple[str, float, Dict]] = []
        for cid, dist, meta in zip(ids, distances, metas):
            sim = 1.0 - float(dist) if dist is not None else 0.0
            out.append((cid, sim, meta or {}))
        return out

    def count(self) -> int:
        try:
            return int(self.collection.count())
        except Exception:
            return 0


def _clean_meta(meta: Dict) -> Dict:
    clean: Dict = {}
    for k, v in (meta or {}).items():
        if isinstance(v, (str, int, float, bool)):
            clean[str(k)] = v
        elif v is not None:
            clean[str(k)] = str(v)
    return clean


def get_vector_store():
    mode = settings.vector_store
    if mode in {"chroma", "auto"}:
        try:
            return ChromaVectorStore()
        except Exception:
            if mode == "chroma":
                # explicit chroma request still falls back so the demo stays usable
                pass
    return JsonVectorStore()


_store = None


def get_active_store():
    global _store
    if _store is None:
        _store = get_vector_store()
    return _store


def reset_store() -> None:
    global _store
    _store = None