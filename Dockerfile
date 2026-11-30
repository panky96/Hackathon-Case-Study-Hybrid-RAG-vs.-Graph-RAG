# syntax=docker/dockerfile:1
# Stage 1: build the React frontend into static assets.
FROM node:22-alpine AS web
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# Stage 2: hardened Python runtime. No secrets are baked in; config arrives as Container App env vars.
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt ./
RUN pip install -r requirements.txt && useradd --create-home --uid 10001 appuser
COPY --chown=appuser:appuser config.py llm.py costar.py ingestion.py azure_store.py hybrid_graph.py \
     knowledge_graph.py agents.py pipeline.py eval.py app.py ./
COPY --chown=appuser:appuser data ./data
COPY --from=web --chown=appuser:appuser /web/dist ./frontend/dist
USER appuser
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=4).status==200 else 1)"
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080", "--proxy-headers"]
