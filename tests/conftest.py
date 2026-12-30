# -*- coding: utf-8 -*-
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Local/CI tests run without a Chroma container by default.
os.environ.setdefault("VECTOR_STORE", "json")
os.environ.setdefault("LLM_MODE", "off")
os.environ.setdefault("EMBEDDING_MODE", "hash")