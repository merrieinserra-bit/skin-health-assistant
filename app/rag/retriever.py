# -*- coding: utf-8 -*-
"""Hybrid retriever: vector + BM25 -> RRF -> heuristic rerank with confidence threshold."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..config import settings
from .embedding import embedding_client, tokenize
from .pipeline import ensure_index, load_chunks
from .store import get_active_store

RRF_K = 60


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    metadata: Dict = field(default_factory=dict)
    score: float = 0.0
    vector_score: float = 0.0
    bm25_score: float = 0.0
    rerank_score: float = 0.0

    def citation(self) -> Dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "section": self.section,
            "snippet": self.text[:160],
            "version": self.metadata.get("version", "2026-12"),
            "publisher": self.metadata.get("publisher", "演示知识库"),
            "license": self.metadata.get("license", "CC BY-NC 4.0（演示自编）"),
        }


@dataclass
class RetrievalResult:
    query: str
    mode: str
    chunks: List[RetrievedChunk]
    confidence: float
    insufficient: bool
    candidate_count: int = 0

    def debug(self) -> Dict:
        return {
            "query": self.query,
            "mode": self.mode,
            "confidence": round(self.confidence, 4),
            "insufficient": self.insufficient,
            "candidate_count": self.candidate_count,
            "chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "title": c.title,
                    "section": c.section,
                    "score": round(c.score, 4),
                    "vector_score": round(c.vector_score, 4),
                    "bm25_score": round(c.bm25_score, 4),
                    "rerank_score": round(c.rerank_score, 4),
                }
                for c in self.chunks
            ],
        }


class BM25Index:
    def __init__(self, chunks: List[Dict]) -> None:
        self.chunks = chunks
        self.k1 = 1.5
        self.b = 0.75
        self.doc_tokens: List[List[str]] = []
        self.doc_len: List[int] = []
        self.df: Counter = Counter()
        for c in chunks:
            tokens = tokenize(f"{c.get('title', '')} {c.get('section', '')} {c.get('text', '')}")
            self.doc_tokens.append(tokens)
            self.doc_len.append(len(tokens))
            for tok in set(tokens):
                self.df[tok] += 1
        self.n = len(chunks)
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 1.0

    def idf(self, token: str) -> float:
        df = self.df.get(token, 0)
        return math.log((self.n - df + 0.5) / (df + 0.5) + 1.0)

    def search(self, query: str, top_k: int = 50, allowed: Optional[set] = None) -> List[Tuple[int, float]]:
        q_tokens = tokenize(query)
        if not q_tokens or not self.n:
            return []
        scores: List[Tuple[int, float]] = []
        for idx, tokens in enumerate(self.doc_tokens):
            if allowed is not None and self.chunks[idx].get("chunk_id") not in allowed:
                continue
            tf = Counter(tokens)
            dl = self.doc_len[idx] or 1
            score = 0.0
            for tok in q_tokens:
                f = tf.get(tok, 0)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                score += self.idf(tok) * f * (self.k1 + 1) / denom
            if score > 0:
                scores.append((idx, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


class HybridRetriever:
    def __init__(self, chunks: List[Dict] | None = None) -> None:
        self.chunks: List[Dict] = chunks or load_chunks()
        self.by_id: Dict[str, Dict] = {c["chunk_id"]: c for c in self.chunks}
        self.bm25 = BM25Index(self.chunks)
        self.store = get_active_store()
        self._token_cache: Dict[str, List[str]] = {}

    def _tokens_for(self, chunk_id: str) -> List[str]:
        if chunk_id not in self._token_cache:
            c = self.by_id.get(chunk_id, {})
            self._token_cache[chunk_id] = tokenize(f"{c.get('title', '')} {c.get('section', '')} {c.get('text', '')}")
        return self._token_cache[chunk_id]

    def _vector_search(self, query: str, top_k: int, allowed: Optional[set]) -> List[Tuple[str, float]]:
        qvec = embedding_client.embed_one(query)
        rows = self.store.query(qvec, top_k=top_k * 2 if allowed else top_k, where=None)
        out: List[Tuple[str, float]] = []
        for cid, sim, _meta in rows:
            if cid not in self.by_id:
                continue
            if allowed is not None and cid not in allowed:
                continue
            out.append((cid, max(0.0, float(sim))))
        return out[:top_k]

    def _bm25_search(self, query: str, top_k: int, allowed: Optional[set]) -> List[Tuple[str, float]]:
        rows = self.bm25.search(query, top_k=top_k * 2 if allowed else top_k, allowed=allowed)
        return [(self.chunks[idx]["chunk_id"], score) for idx, score in rows][:top_k]

    def _make_chunk(self, cid: str, **kwargs) -> RetrievedChunk:
        c = self.by_id[cid]
        return RetrievedChunk(
            chunk_id=cid,
            doc_id=c.get("doc_id", ""),
            title=c.get("title", ""),
            section=c.get("section", ""),
            text=c.get("text", ""),
            metadata=c.get("metadata", {}) or {},
            **kwargs,
        )

    def rerank(self, query: str, query_tokens: List[str], candidates: List[str], vec_scores: Dict[str, float], bm25_scores: Dict[str, float]) -> List[Tuple[str, float]]:
        max_bm25 = max(bm25_scores.values()) if bm25_scores else 1.0
        # Use bigrams and ASCII words only: unigrams (的/怎/么) make every chunk look similar.
        q_terms = {t for t in query_tokens if len(t) >= 2}
        denom = max(1, len(q_terms))
        scored: List[Tuple[str, float]] = []
        for cid in candidates:
            c = self.by_id[cid]
            doc_terms = {t for t in self._tokens_for(cid) if len(t) >= 2}
            overlap = len(q_terms & doc_terms) / denom
            v = vec_scores.get(cid, 0.0)
            b = bm25_scores.get(cid, 0.0) / max_bm25 if max_bm25 else 0.0
            title_text = f"{c.get('title', '')} {c.get('section', '')}"
            title_terms = {t for t in tokenize(title_text) if len(t) >= 2}
            title_hit = len(q_terms & title_terms) / denom
            score = 0.42 * overlap + 0.18 * v + 0.25 * b + 0.15 * title_hit
            scored.append((cid, round(score, 6)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        mode: Optional[str] = None,
        threshold: Optional[float] = None,
        filters: Optional[Dict] = None,
    ) -> RetrievalResult:
        top_k = top_k or settings.top_k
        mode = mode or ("hybrid_rerank" if settings.rerank_enabled else "hybrid")
        if threshold is None:
            threshold = {
                "vector": settings.vector_threshold,
                "hybrid": settings.hybrid_threshold,
                "hybrid_rerank": settings.rerank_threshold,
            }.get(mode, settings.vector_threshold)
        query = (query or "").strip()

        allowed: Optional[set] = None
        if filters:
            allowed = set()
            for c in self.chunks:
                meta = c.get("metadata", {}) or {}
                ok = True
                for k, v in filters.items():
                    if str(c.get(k, meta.get(k, ""))) != str(v):
                        ok = False
                        break
                if ok:
                    allowed.add(c["chunk_id"])

        if not query:
            return RetrievalResult(query=query, mode=mode, chunks=[], confidence=0.0, insufficient=True)

        vec_rows = self._vector_search(query, settings.recall_k, allowed)
        vec_scores = {cid: sim for cid, sim in vec_rows}
        bm25_rows = self._bm25_search(query, settings.recall_k, allowed)
        bm25_scores = {cid: s for cid, s in bm25_rows}

        if mode == "vector":
            ranked = sorted(vec_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
            chunks = [
                self._make_chunk(cid, score=sim, vector_score=sim, bm25_score=bm25_scores.get(cid, 0.0))
                for cid, sim in ranked
            ]
            confidence = chunks[0].score if chunks else 0.0
            return RetrievalResult(query=query, mode=mode, chunks=chunks, confidence=confidence, insufficient=confidence < threshold, candidate_count=len(vec_rows))

        # RRF fusion
        rrf: Dict[str, float] = {}
        for rank, (cid, _s) in enumerate(vec_rows):
            rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
        for rank, (cid, _s) in enumerate(bm25_rows):
            rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
        fused = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:max(30, top_k)]

        if mode == "hybrid":
            chunks = []
            for cid, rscore in fused[:top_k]:
                v = vec_scores.get(cid, 0.0)
                b = bm25_scores.get(cid, 0.0)
                b_norm = b / max(bm25_scores.values()) if bm25_scores else 0.0
                score = 0.55 * v + 0.25 * b_norm + 0.20 * min(1.0, rscore / 0.033)
                chunks.append(self._make_chunk(cid, score=round(score, 6), vector_score=v, bm25_score=b))
            chunks.sort(key=lambda c: c.score, reverse=True)
            confidence = chunks[0].score if chunks else 0.0
            return RetrievalResult(query=query, mode=mode, chunks=chunks, confidence=confidence, insufficient=confidence < threshold, candidate_count=len(fused))

        # hybrid_rerank
        q_tokens = tokenize(query)
        scored = self.rerank(query, q_tokens, [cid for cid, _ in fused], vec_scores, bm25_scores)
        kept: List[RetrievedChunk] = []
        for cid, score in scored:
            if score >= threshold:
                kept.append(
                    self._make_chunk(
                        cid,
                        score=score,
                        vector_score=vec_scores.get(cid, 0.0),
                        bm25_score=bm25_scores.get(cid, 0.0),
                        rerank_score=score,
                    )
                )
            if len(kept) >= top_k:
                break
        confidence = scored[0][1] if scored else 0.0
        top_chunks = kept
        if confidence < threshold:
            top_chunks = []
        return RetrievalResult(
            query=query,
            mode=mode,
            chunks=top_chunks,
            confidence=confidence,
            insufficient=confidence < threshold or not top_chunks,
            candidate_count=len(fused),
        )


_retriever: HybridRetriever | None = None


def get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        ensure_index()
        _retriever = HybridRetriever()
    return _retriever


def reset_retriever() -> None:
    global _retriever
    _retriever = None