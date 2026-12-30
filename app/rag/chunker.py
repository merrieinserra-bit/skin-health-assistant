# -*- coding: utf-8 -*-
"""Cleaning, deduplication and heading-aware chunking (500-800 chars, 80 overlap)."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

from .parsers import ParsedDocument

CHUNK_MIN = 500
CHUNK_MAX = 800
CHUNK_OVERLAP = 80

HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
BOILERPLATE_RE = re.compile(r"(关注我们|点击关注|免责声明：本文|版权归原作者|扫描二维码|广告|https?://\S+)")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    metadata: Dict[str, str]

    def to_dict(self) -> Dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "section": self.section,
            "text": self.text,
            "metadata": self.metadata,
        }

    def embed_text(self) -> str:
        return f"{self.title}\n{self.section}\n{self.text}"


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\u3000]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_document(text: str) -> str:
    """Remove running headers/footers, ads, urls and garbage while keeping headings."""
    lines: List[str] = []
    for raw in normalize_text(text).splitlines():
        line = raw.strip()
        if not line:
            lines.append("")
            continue
        if BOILERPLATE_RE.search(line) and not line.startswith("#"):
            continue
        if len(line) <= 2 and not line.startswith("#"):
            continue
        lines.append(line)
    result = "\n".join(lines)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def body_fingerprint(text: str) -> str:
    normalized = re.sub(r"\s+", "", text)
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()


def _split_long_paragraph(paragraph: str, chunk_size: int, overlap: int) -> List[str]:
    sentences = re.split(r"(?<=[。！？；!?;])", paragraph)
    sentences = [s.strip() for s in sentences if s.strip()]
    chunks: List[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            step = max(1, chunk_size - overlap)
            for i in range(0, len(sentence), step):
                chunks.append(sentence[i:i + chunk_size])
            continue
        candidate = (current + sentence) if current else sentence
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
                current = current[-overlap:] + sentence if len(current) >= overlap else sentence
                if len(current) > chunk_size:
                    chunks.append(current[:chunk_size])
                    current = current[-overlap:]
            else:
                current = sentence
    if current:
        chunks.append(current)
    return chunks


def split_sections(text: str) -> List[Tuple[str, str]]:
    sections: List[Tuple[str, str]] = []
    current_section = "正文"
    buffer: List[str] = []
    for line in text.splitlines():
        m = HEADING_RE.match(line.strip())
        if m:
            if buffer and "".join(buffer).strip():
                sections.append((current_section, "\n".join(buffer).strip()))
            current_section = m.group(2).strip()
            buffer = []
        else:
            buffer.append(line)
    if buffer and "".join(buffer).strip():
        sections.append((current_section, "\n".join(buffer).strip()))
    return sections or [("正文", text)]


def chunk_section(
    text: str,
    doc_id: str,
    title: str,
    section: str,
    metadata: Dict[str, str],
    chunk_seq_start: int,
    chunk_size: int = CHUNK_MAX,
    overlap: int = CHUNK_OVERLAP,
) -> Tuple[List[Chunk], int]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: List[Chunk] = []
    current = ""
    seq = chunk_seq_start

    def emit(body: str) -> None:
        nonlocal seq
        body = body.strip()
        if len(body) < 8:
            return
        chunk_id = f"{doc_id}#c{seq:03d}"
        meta = dict(metadata)
        meta.update({"chunk_id": chunk_id, "doc_id": doc_id, "section": section, "file_type": metadata.get("file_type", "md")})
        chunks.append(Chunk(chunk_id=chunk_id, doc_id=doc_id, title=title, section=section, text=body, metadata=meta))
        seq += 1

    for paragraph in paragraphs:
        base = current
        candidate = f"{base}\n\n{paragraph}" if base else paragraph
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            emit(current)
            tail = current[-overlap:] if len(current) >= overlap else current
            candidate = f"{tail}{paragraph}"
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                parts = _split_long_paragraph(candidate, chunk_size, overlap)
                for part in parts[:-1]:
                    emit(part)
                current = parts[-1] if parts else ""
        else:
            parts = _split_long_paragraph(paragraph, chunk_size, overlap)
            for part in parts[:-1]:
                emit(part)
            current = parts[-1] if parts else ""
    if current:
        emit(current)

    # Merge a very short tail into previous chunk when possible.
    if len(chunks) >= 2 and len(chunks[-1].text) < 300 and len(chunks[-2].text) + len(chunks[-1].text) <= chunk_size + 80:
        merged = chunks[-2].text + "\n\n" + chunks[-1].text
        chunks[-2].text = merged[:chunk_size] if len(merged) > chunk_size else merged
        chunks.pop()
    return chunks, seq


def chunk_document(doc: ParsedDocument, seen_fingerprints: set | None = None) -> List[Chunk]:
    """Clean, deduplicate and chunk a parsed document."""
    seen = seen_fingerprints if seen_fingerprints is not None else set()
    text = clean_document(doc.text)
    if not text:
        return []
    fp = body_fingerprint(text)
    if fp in seen:
        return []
    seen.add(fp)

    metadata = dict(doc.metadata or {})
    metadata["source_path"] = doc.source_path
    metadata["file_type"] = doc.file_type
    metadata["kind"] = "doc"
    metadata["fingerprint"] = fp

    all_chunks: List[Chunk] = []
    seq = 1
    for section, body in split_sections(text):
        chunks, seq = chunk_section(body, doc.doc_id, doc.title, section, metadata, seq)
        all_chunks.extend(chunks)
    return all_chunks


def chunk_faq_items(
    faq_items: List[Dict],
    source_meta: Dict[str, str] | None = None,
    doc_titles: Dict[str, str] | None = None,
) -> List[Chunk]:
    """Every FAQ item becomes a single chunk and keeps its source document id."""
    source_meta = source_meta or {}
    doc_titles = doc_titles or {}
    chunks: List[Chunk] = []
    for idx, item in enumerate(faq_items, start=1):
        qid = str(item.get("id") or f"faq-{idx:03d}")
        question = str(item.get("question", "")).strip()
        answer = str(item.get("answer", "")).strip()
        if not question or not answer:
            continue
        doc_id = str(item.get("doc") or "faq")
        title = str(item.get("title") or doc_titles.get(doc_id) or "皮肤健康常见问题 FAQ")
        chunk_id = f"faq#{qid}"
        meta = {
            "chunk_id": chunk_id,
            "doc_id": doc_id,
            "section": f"FAQ-{qid}",
            "file_type": "faq",
            "kind": "faq",
            "source": source_meta.get("source", "公开健康科普整理（演示）"),
            "publisher": source_meta.get("publisher", "演示知识库"),
            "version": source_meta.get("version", "2026-12"),
            "license": source_meta.get("license", "CC BY-NC 4.0（演示自编）"),
        }
        text = f"问：{question}\n答：{answer}"
        chunks.append(Chunk(chunk_id=chunk_id, doc_id=doc_id, title=title, section=f"FAQ-{qid}", text=text, metadata=meta))
    return chunks