#!/bin/sh
set -eu

# Wait until the Chroma HTTP service accepts TCP connections (max 60s).
python - <<'PY'
import os, socket, time
mode = os.getenv("VECTOR_STORE", "auto").lower()
if mode in {"chroma", "auto"}:
    host = os.getenv("CHROMA_HOST", "chroma")
    port = int(os.getenv("CHROMA_PORT", "8000"))
    for _ in range(60):
        try:
            with socket.create_connection((host, port), timeout=2):
                print(f"[start] chroma reachable at {host}:{port}", flush=True)
                break
        except OSError:
            time.sleep(1)
    else:
        print("[start] WARNING: chroma not reachable in 60s; app will use JSON fallback", flush=True)
PY

python scripts/build_kb.py --if-empty

exec uvicorn app.main:app --host 0.0.0.0 --port 8000