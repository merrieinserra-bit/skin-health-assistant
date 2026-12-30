# -*- coding: utf-8 -*-
"""Document parsers for md/txt/docx/pdf files."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass
class ParsedDocument:
    doc_id: str
    title: str
    text: str
    file_type: str
    source_path: str
    metadata: Dict[str, str] = field(default_factory=dict)


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\u3000]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_markdown(path: Path) -> ParsedDocument:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    title = path.stem
    metadata: Dict[str, str] = {}
    lines = raw.splitlines()
    for line in lines[:12]:
        m = re.match(r"^>\s*([\w\u4e00-\u9fff]+)\s*[:：]\s*(.*)$", line.strip())
        if m:
            metadata[m.group(1)] = m.group(2).strip()
    for line in lines:
        if line.startswith("# "):
            title = line[2:].strip()
            break
    body = _clean_text(raw)
    return ParsedDocument(doc_id=path.stem, title=title, text=body, file_type="md", source_path=str(path), metadata=metadata)


def parse_txt(path: Path) -> ParsedDocument:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    title = path.stem
    for line in raw.splitlines():
        if line.strip():
            title = line.strip()[:40]
            break
    return ParsedDocument(doc_id=path.stem, title=title, text=_clean_text(raw), file_type="txt", source_path=str(path))


def parse_docx(path: Path) -> ParsedDocument:
    from docx import Document

    doc = Document(str(path))
    parts = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    text = _clean_text("\n\n".join(parts))
    title = path.stem
    if parts:
        title = parts[0].lstrip("# ").strip()[:60]
    return ParsedDocument(doc_id=path.stem, title=title, text=text, file_type="docx", source_path=str(path))


def parse_pdf(path: Path) -> ParsedDocument:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: List[str] = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    text = _clean_text("\n\n".join(pages))
    return ParsedDocument(doc_id=path.stem, title=path.stem, text=text, file_type="pdf", source_path=str(path))


PARSERS = {".md": parse_markdown, ".markdown": parse_markdown, ".txt": parse_txt, ".docx": parse_docx, ".pdf": parse_pdf}


def parse_file(path: Path) -> ParsedDocument:
    suffix = path.suffix.lower()
    if suffix not in PARSERS:
        raise ValueError(f"unsupported file type: {path.suffix}")
    return PARSERS[suffix](path)