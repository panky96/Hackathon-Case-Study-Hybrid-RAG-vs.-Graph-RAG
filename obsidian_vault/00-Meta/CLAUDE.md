# Master Rules (Second Brain)

Keep this file at or under 250 lines. Overflow goes into linked notes.

## Project
- Hybrid RAG vs Graph RAG benchmark on LangChain + LangGraph, 50,000-user target on Azure.
- Source of truth for config: `config.py` (every env var has a default there).
- Secrets: `.env` locally, GitHub Secrets and Container App secrets in Azure. Never in git.

## Model routing (OpenRouter)
- LLM and judge: see `.env` keys `OPENROUTER_MODEL_LLM`, `OPENROUTER_MODEL_JUDGE`.
- Fallback: `OPENROUTER_MODEL_FALLBACK`.
- Selection method: `scripts/pick_model.py` (cheapest candidate passing extraction, injection, citation checks).
- Current status: candidate models were blocked by the account's OpenRouter guardrail and data-policy settings. See [[decisions]].

## Azure schema
- Subscription: `PRODUCTION_Central_1777433995267`. Resource group `rg-rag-benchmark`, region `eastus`.
- Blob containers: `raw-docs`, `parsed-chunks`, `graph-snapshots`.
- Cosmos DB NoSQL database `rag-benchmark`, partition key `/tenant_id`, autoscale max 4000 RU/s.
  - `chunks`: vector path `/embedding`, 768 dims, cosine, diskANN (policy in `infra/cosmos/`).
  - `graph`: adjacency documents.
  - `traces`: observability JSON, one document per request.
- Redis: query embeddings, LLM completions and graph hops, TTL `CACHE_TTL_SECONDS` = 7200 (2 hours).

## Locked API contracts (app.py)
- `POST /chat` takes question, pipeline (hybrid|graph), area, tenant_id, hyper, node_flags, node_filter, edge_filter.
- `POST /compare` runs both pipelines on one query.
- `POST /ingest` multipart: files, area, tenant_id, chunk_size.
- `GET /graph`, `GET /workflow`, `GET /kpis`, `GET /observability/logs`, `POST /redteam/run`, `POST /eval/run`, `GET /health`, `GET /config`.
- Hyper ranges: chunk_size 256-1024, top_k 5-20, rrf_k 10-100, max_hops 1-3.

## Answer contract
- CO-STAR system prompt (`costar.py`). Every factual sentence cites `[Source: file | chunk_id]`.
- Missing evidence is disclosed, never extrapolated.
- Healthcare answers are PHI-redacted before return.

## Deployment
- Feature work goes on `feature/*`. CI runs on every branch.
- `deploy.yml` deploys on push to `main` only. Never push to `main` without an explicit go-ahead.
