# -*- coding: utf-8 -*-
"""CLI: build the knowledge index from data/knowledge_base + data/faq/faq.json."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.rag.pipeline import MANIFEST_FILE, build_index  # noqa: E402
from app.rag.retriever import reset_retriever  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--if-empty", action="store_true", help="skip rebuilding when an index already exists")
    args = parser.parse_args()
    if args.if_empty and MANIFEST_FILE.is_file():
        print(MANIFEST_FILE.read_text(encoding="utf-8"))
        return 0
    manifest = build_index(force=True)
    reset_retriever()
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())