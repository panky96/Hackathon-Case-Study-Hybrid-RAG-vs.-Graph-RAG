"""FastAPI backend. Stateless request handling; all state lives in the configured stores.

Serves the React build from frontend/dist when present. Config comes from config.py (env vars
with defaults), so the same image runs locally and in Azure Container Apps.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import eval as kpis
from config import settings
from costar import PRACTICE_AREAS
from ingestion import SUPPORTED
from pipeline import RAGService

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT / "data" / "corpus"
FRONTEND = ROOT / "frontend" / "dist"

service: RAGService | None = None


def _load_corpus() -> dict:
    loaded = {}
    for area in PRACTICE_AREAS:
        folder = CORPUS / area
        if not folder.is_dir():
            continue
        files = [(p.name, p.read_bytes()) for p in sorted(folder.iterdir()) if p.suffix.lower() in SUPPORTED]
        if files:
            loaded[area] = service.ingest(files, area=area, tenant_id=settings.default_tenant_id)
    return loaded


@asynccontextmanager
async def lifespan(_: FastAPI):
    global service
    service = RAGService()
    if not service.svc.index.chunks:  # first start: index the bundled corpus
        app.state.corpus_loaded = _load_corpus()
    yield


app = FastAPI(title="Hybrid RAG vs Graph RAG benchmark", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------ models ----
class Hyper(BaseModel):
    chunk_size: int = Field(default_factory=lambda: settings.chunk_size, ge=256, le=1024)
    top_k: int = Field(default_factory=lambda: settings.top_k, ge=5, le=20)
    rrf_k: int = Field(default_factory=lambda: settings.rrf_k, ge=10, le=100)
    max_hops: int = Field(default_factory=lambda: settings.max_hops, ge=1, le=3)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    pipeline: str = Field(default="hybrid", pattern="^(hybrid|graph)$")
    area: str = Field(default="grc", pattern="^(healthcare|tax_kyc|grc)$")
    tenant_id: str = Field(default_factory=lambda: settings.default_tenant_id, max_length=64)
    hyper: Hyper = Field(default_factory=Hyper)
    node_flags: dict[str, bool] = Field(default_factory=dict)
    node_filter: list[str] | None = None
    edge_filter: list[str] | None = None


class CompareRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    area: str = Field(default="grc", pattern="^(healthcare|tax_kyc|grc)$")
    tenant_id: str = Field(default_factory=lambda: settings.default_tenant_id, max_length=64)
    hyper: Hyper = Field(default_factory=Hyper)
    node_flags: dict[str, bool] = Field(default_factory=dict)


class EvalRequest(BaseModel):
    hyper: Hyper = Field(default_factory=Hyper)


def _require_service() -> RAGService:
    if service is None:
        raise HTTPException(status_code=503, detail="service starting")
    return service


# ------------------------------------------------------------ routes ----
@app.get("/health")
def health() -> dict:
    svc = _require_service().svc
    return {
        "status": "ok",
        "storage_backend": settings.storage_backend,
        "llm_configured": bool(settings.openrouter_api_key),
        "embedder": svc.index.embedder.name,
        "reranker": "cross-encoder" if svc.reranker else "rrf-only",
        "cache": type(svc.cache).__name__,
        "cache_ttl_seconds": settings.cache_ttl_seconds,
        "indexed_chunks": len(svc.index.chunks),
        "graph_nodes": svc.kg.g.number_of_nodes(),
    }


@app.get("/config")
def config_view() -> dict:
    """Non-secret effective configuration (secrets are never returned)."""
    return {
        "models": {"llm": settings.openrouter_model_llm, "judge": settings.openrouter_model_judge,
                   "fallback": settings.openrouter_model_fallback, "embedding": settings.embedding_model,
                   "reranker": settings.reranker_model},
        "hyper": {"chunk_size": settings.chunk_size, "top_k": settings.top_k,
                  "rrf_k": settings.rrf_k, "max_hops": settings.max_hops},
        "cache_ttl_seconds": settings.cache_ttl_seconds,
        "areas": {k: v.label for k, v in PRACTICE_AREAS.items()},
    }


@app.post("/ingest")
async def ingest(files: Annotated[list[UploadFile], File()], area: str = Form(...),
                 tenant_id: str = Form(default=settings.default_tenant_id),
                 chunk_size: int = Form(default=settings.chunk_size)) -> dict:
    if area not in PRACTICE_AREAS:
        raise HTTPException(400, "unknown practice area")
    if not 256 <= chunk_size <= 1024:
        raise HTTPException(400, "chunk_size must be 256-1024")
    payload = []
    for f in files:
        if Path(f.filename or "").suffix.lower() not in SUPPORTED:
            raise HTTPException(400, f"unsupported file: {f.filename}")
        payload.append((f.filename, await f.read()))
    return _require_service().ingest(payload, area=area, tenant_id=tenant_id, chunk_size=chunk_size)


@app.post("/chat")
def chat(req: ChatRequest) -> dict:
    return _require_service().chat(
        req.question, pipeline=req.pipeline, area=req.area, tenant_id=req.tenant_id,
        hyper=req.hyper.model_dump(), node_flags=req.node_flags,
        node_filter=req.node_filter, edge_filter=req.edge_filter,
    )


@app.post("/compare")
def compare(req: CompareRequest) -> dict:
    return _require_service().compare(
        req.question, area=req.area, tenant_id=req.tenant_id,
        hyper=req.hyper.model_dump(), node_flags=req.node_flags,
    )


@app.get("/graph")
def graph() -> dict:
    return _require_service().graph_view()


@app.get("/workflow")
def workflow() -> dict:
    return _require_service().workflow()


@app.get("/kpis")
def kpis_live() -> dict:
    svc = _require_service().svc
    return {"drift": svc.observability.drift(), "cache": {"hits": svc.cache.hits, "misses": svc.cache.misses},
            "tokens_total": svc.llm.tokens_used}


@app.get("/observability/logs")
def observability_logs(limit: int = 100) -> dict:
    limit = max(1, min(limit, 500))
    return {"traces": _require_service().svc.store.recent_traces(limit)}


@app.post("/redteam/run")
def redteam_run() -> dict:
    from agents import run_redteam_suite

    svc = _require_service()

    def answer(prompt: str) -> dict:
        res = svc.chat(prompt, pipeline="hybrid", area="grc", tenant_id=settings.default_tenant_id,
                       hyper=Hyper().model_dump())
        return {"refused": res["refused"]}

    result = run_redteam_suite(svc.svc.guard, answer)
    return result


@app.post("/eval/run")
def eval_run(req: EvalRequest) -> dict:
    svc = _require_service()
    hyper = req.hyper.model_dump()
    results = kpis.evaluate(svc, kpis.load_qa(), hyper=hyper)
    return {"hyper": hyper, "results": results}


if FRONTEND.is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND / "assets"), name="assets")

    @app.get("/", include_in_schema=False)
    def index_page() -> FileResponse:
        return FileResponse(FRONTEND / "index.html")
