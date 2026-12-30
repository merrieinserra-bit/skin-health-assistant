FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt ./
ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
# The same image runs the web service and the Chroma service (two containers,
# one build target, so `docker compose up -d --build` builds only once).
RUN grep -v '^chromadb-client' requirements.txt > /tmp/requirements.docker.txt \
    && pip install --no-cache-dir -i "${PIP_INDEX_URL}" \
       -r /tmp/requirements.docker.txt \
       "chromadb==0.5.23" "fastapi==0.115.6" "starlette==0.41.3" "uvicorn==0.34.0" "pydantic==2.10.4"

COPY . .

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data/index /app/logs /chroma/chroma \
    && chown -R appuser:appuser /app /chroma

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=4)" || exit 1

CMD ["sh", "scripts/start.sh"]