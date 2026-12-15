# syntax=docker/dockerfile:1.7
# Healthcare Graph RAG: API + UI. Multi-stage, python:3.11-slim, non-root, model + index baked in so cold starts are fast.
#   docker build -t healthcare-graph-rag .
#   docker run --rm -p 8000:8000 -e API_KEYS='ops=<16+ char secret>:admin:*' healthcare-graph-rag
ARG PYTHON_IMAGE=python:3.11-slim

# ---- 1. deps: venv with runtime dependencies only (compilers stay in this stage) -------------------------------------------
FROM ${PYTHON_IMAGE} AS deps
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY pyproject.toml /tmp/pyproject.toml
# CPU-only torch first: the default wheel drags in ~2.5 GB of CUDA libraries the image never uses.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
# Dependencies come from pyproject.toml (single source of truth); test/data-generation-only packages are left out.
RUN python - <<'PY' > /tmp/requirements.txt
import re, tomllib
skip = {"pytest", "pytest-asyncio", "reportlab"}
deps = tomllib.load(open("/tmp/pyproject.toml", "rb"))["project"]["dependencies"]
print("\n".join(d for d in deps if re.split(r"[<>=!~\[ ;]", d, maxsplit=1)[0].lower() not in skip))
PY
RUN pip install -r /tmp/requirements.txt

# ---- 2. model: bge-base-en-v1.5 baked into the image (no network, no download on first request) ---------------------------
FROM deps AS model
ARG EMBEDDING_MODEL=BAAI/bge-base-en-v1.5
ENV HF_HOME=/opt/hf
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('${EMBEDDING_MODEL}').encode(['warm up'])"

# ---- 3. index: run the ingest pipeline on the synthetic corpus so the container starts with a ready index ----------------
FROM model AS index
ENV HF_HOME=/opt/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 BACKEND=local EMBEDDING_MODE=bge
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY scripts ./scripts
COPY data/raw ./data/raw
COPY data/terminology ./data/terminology
RUN python -m scripts.ingest

# ---- 4. runtime ---------------------------------------------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 tini && rm -rf /var/lib/apt/lists/* \
 && groupadd --system --gid 10001 app && useradd --system --uid 10001 --gid app --home-dir /app --shell /usr/sbin/nologin app
ENV PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/opt/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
    BACKEND=local EMBEDDING_MODE=bge LLM_MODE=mock LOG_LEVEL=INFO \
    PORT=8000 WEB_CONCURRENCY=2
WORKDIR /app
COPY --from=deps  /opt/venv /opt/venv
COPY --from=model /opt/hf    /opt/hf
COPY --from=index --chown=app:app /app/data/local ./data/local
COPY --chown=app:app src ./src
COPY --chown=app:app scripts ./scripts
COPY --chown=app:app data/raw ./data/raw
COPY --chown=app:app data/eval ./data/eval
COPY --chown=app:app data/terminology ./data/terminology
COPY --chown=app:app docs/kpi_report.json ./docs/kpi_report.json
COPY --chown=app:app tests/red_team ./tests/red_team
# runtime-writable paths (RCA reports, local telemetry); everything else stays root-owned and read-only to the app user
RUN mkdir -p docs/rca data/local/telemetry && chown -R app:app docs data/local
USER app
EXPOSE 8000
# /health returns 503 when the index or cache is unavailable, which urlopen raises on -> container marked unhealthy.
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import os,urllib.request as u; u.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/health', timeout=4)"]
# tini reaps children and forwards SIGTERM so uvicorn can drain; each worker loads its own copy of the index.
ENTRYPOINT ["tini", "--"]
CMD ["sh", "-c", "exec uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT} --workers ${WEB_CONCURRENCY} --no-server-header --proxy-headers --forwarded-allow-ips='*'"]
