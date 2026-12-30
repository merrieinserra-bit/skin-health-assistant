# -*- coding: utf-8 -*-
"""Knowledge-base ingestion pipeline: parse -> clean -> dedupe -> chunk -> embed -> index."""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from ..config import FAQ_FILE, INDEX_DIR, KB_DIR, settings
from .chunker import Chunk, chunk_document, chunk_faq_items
from .embedding import embedding_client
from .parsers import parse_file
from .store import get_active_store, reset_store

CHUNKS_FILE = INDEX_DIR / "chunks.json"
MANIFEST_FILE = INDEX_DIR / "manifest.json"
SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".docx", ".pdf"}


def _load_faq(doc_titles: Dict[str, str] | None = None) -> List[Chunk]:
    if not FAQ_FILE.is_file():
        return []
    try:
        data = json.loads(FAQ_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(data, dict):
        items = data.get("items", [])
        meta = data.get("metadata", {})
    else:
        items, meta = data, {}
    return chunk_faq_items(items, meta, doc_titles=doc_titles)


def collect_chunks() -> List[Chunk]:
    chunks: List[Chunk] = []
    seen = set()
    doc_titles: Dict[str, str] = {}
    files = sorted([p for p in KB_DIR.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES and not p.name.startswith(".")])
    for path in files:
        try:
            doc = parse_file(path)
        except Exception:
            continue
        doc_titles[doc.doc_id] = doc.title
        chunks.extend(chunk_document(doc, seen))
    chunks.extend(_load_faq(doc_titles))
    return chunks


def build_index(force: bool = True) -> Dict:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    if not force and CHUNKS_FILE.is_file() and MANIFEST_FILE.is_file():
        return json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))

    chunks = collect_chunks()
    texts = [c.embed_text() for c in chunks]
    embeddings: List[List[float]] = []
    batch = 32
    for i in range(0, len(texts), batch):
        embeddings.extend(embedding_client.embed(texts[i:i + batch]))

    store = get_active_store()
    store.replace_all(
        ids=[c.chunk_id for c in chunks],
        embeddings=embeddings,
        metadatas=[_vector_meta(c) for c in chunks],
    )
    CHUNKS_FILE.write_text(json.dumps([c.to_dict() for c in chunks], ensure_ascii=False), encoding="utf-8")

    file_types = Counter()
    doc_chunks = [c for c in chunks if (c.metadata or {}).get("kind") != "faq"]
    faq_chunks = [c for c in chunks if (c.metadata or {}).get("kind") == "faq"]
    for c in doc_chunks:
        file_types[c.metadata.get("file_type", "unknown")] += 1
    doc_count = len({c.doc_id for c in doc_chunks})
    faq_count = len(faq_chunks)
    total_chars = sum(len(c.text) for c in chunks)
    doc_lengths = [len(c.text) for c in doc_chunks]
    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "document_count": doc_count,
        "faq_count": faq_count,
        "chunk_count": len(chunks),
        "doc_chunk_count": len(doc_chunks),
        "faq_chunk_count": len(faq_chunks),
        "total_chars": total_chars,
        "doc_total_chars": sum(doc_lengths),
        "doc_avg_chunk_chars": round(sum(doc_lengths) / len(doc_lengths), 1) if doc_lengths else 0,
        "doc_chunk_min_chars": min(doc_lengths) if doc_lengths else 0,
        "doc_chunk_max_chars": max(doc_lengths) if doc_lengths else 0,
        "avg_chunk_chars": round(total_chars / len(chunks), 1) if chunks else 0,
        "file_types": dict(file_types),
        "chunk_min": 500,
        "chunk_max": 800,
        "chunk_overlap": 80,
        "split_basis": "标题层级优先、语义段落其次；FAQ 单条成块",
        "embedding_backend": embedding_client.backend_name,
        "embedding_model_config": settings.embedding_model,
        "vector_store": store.name,
        "top_k": settings.top_k,
        "vector_threshold": settings.vector_threshold,
    }
    MANIFEST_FILE.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def _vector_meta(c: Chunk) -> Dict:
    return {
        "doc_id": c.doc_id,
        "title": c.title,
        "section": c.section,
        "file_type": c.metadata.get("file_type", "md"),
        "publisher": c.metadata.get("publisher", "演示知识库"),
        "version": c.metadata.get("version", "2026-12"),
    }


def load_chunks() -> List[Dict]:
    if not CHUNKS_FILE.is_file():
        build_index(force=True)
    return json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))


def load_manifest() -> Dict:
    if not MANIFEST_FILE.is_file():
        return build_index(force=True)
    return json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))


def ensure_index() -> Dict:
    """Build the index when missing; if using a remote vector store, rebuild on cold start."""
    need_build = not CHUNKS_FILE.is_file() or not MANIFEST_FILE.is_file()
    if not need_build and settings.vector_store in {"chroma", "auto"}:
        try:
            store = get_active_store()
            manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
            if store.name.startswith("chroma") and store.count() == 0:
                need_build = True
            if store.name != manifest.get("vector_store"):
                need_build = True
        except Exception:
            need_build = True
    if need_build:
        reset_store()
        return build_index(force=True)
    return json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))