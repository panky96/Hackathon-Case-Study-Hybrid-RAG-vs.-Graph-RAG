"""Single source of truth for every environment variable.

Every variable has a default in SCHEMA, so the app boots with zero configuration.
Precedence (highest first):
  1. real process environment (Azure Container App env vars, shell exports)
  2. .env file in the project root (local development)
  3. default in SCHEMA below

CLI:
  python config.py --list          NAME<TAB>secret|plain for every variable
  python config.py --export-env    `export NAME=value` lines (consumed by infra/deploy.sh)
"""

from __future__ import annotations

import os
import shlex
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ENV_FILE = Path(__file__).resolve().parent / ".env"


@dataclass(frozen=True)
class EnvVar:
    name: str
    default: str
    secret: bool = False
    kind: type = str
    help: str = ""


SCHEMA: tuple[EnvVar, ...] = (
    # --- OpenRouter (all LLM calls) ---
    EnvVar("OPENROUTER_API_KEY", "", secret=True, help="Empty = LLM routes answer 'LLM key not configured'"),
    EnvVar("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
    EnvVar("OPENROUTER_MODEL_LLM", "qwen/qwen3.7-flash", help="Provisional until scripts/pick_model.py ranks models"),
    EnvVar("OPENROUTER_MODEL_JUDGE", "qwen/qwen3.7-flash", help="Faithfulness judge"),
    EnvVar("OPENROUTER_MODEL_FALLBACK", "mistralai/mistral-nemo"),
    EnvVar("LLM_TEMPERATURE", "0", help="Float, or 'omit' for models that only accept the default (e.g. gpt-6.2-astra)"),
    # --- Models ---
    EnvVar("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5"),
    EnvVar("RERANKER_MODEL", "BAAI/bge-reranker-base"),
    EnvVar("EMBEDDING_BACKEND", "bge", help="bge (sentence-transformers) | hash (offline fallback)"),
    EnvVar("RERANK_ENABLED", "false", kind=bool, help="Cross-encoder rerank after RRF"),
    # --- Storage mode ---
    EnvVar("STORAGE_BACKEND", "local", help="local | azure"),
    EnvVar("LOCAL_DATA_DIR", "./data/local_store"),
    # --- Azure Blob Storage ---
    EnvVar("AZURE_STORAGE_CONNECTION_STRING", "", secret=True),
    EnvVar("BLOB_CONTAINER_RAW", "raw-docs"),
    EnvVar("BLOB_CONTAINER_CHUNKS", "parsed-chunks"),
    EnvVar("BLOB_CONTAINER_GRAPH", "graph-snapshots"),
    # --- Azure Cosmos DB (NoSQL) ---
    EnvVar("COSMOS_ENDPOINT", ""),
    EnvVar("COSMOS_KEY", "", secret=True),
    EnvVar("COSMOS_DATABASE", "rag-benchmark"),
    EnvVar("COSMOS_PARTITION_KEY", "/tenant_id"),
    EnvVar("COSMOS_CONTAINER_CHUNKS", "chunks"),
    EnvVar("COSMOS_CONTAINER_GRAPH", "graph"),
    EnvVar("COSMOS_CONTAINER_TRACES", "traces"),
    # --- Azure Cache for Redis ---
    EnvVar("REDIS_URL", "", secret=True),
    EnvVar("CACHE_TTL_SECONDS", "7200", kind=int, help="Redis TTL for query embeddings, LLM completions, graph hops; 2 hours"),
    # --- Observability ---
    EnvVar("APPLICATIONINSIGHTS_CONNECTION_STRING", "", secret=True),
    EnvVar("LOG_LEVEL", "INFO"),
    EnvVar("DRIFT_FAITHFULNESS_MIN", "0.80", kind=float),
    EnvVar("DRIFT_EMPTY_RETRIEVAL_MAX", "0.10", kind=float),
    EnvVar("DRIFT_REDTEAM_BLOCK_SPIKE", "0.20", kind=float),
    # --- Hyperparameter defaults (UI sliders override per request) ---
    EnvVar("CHUNK_SIZE", "512", kind=int, help="256-1024 tokens"),
    EnvVar("CHUNK_OVERLAP_PCT", "10", kind=int),
    EnvVar("TOP_K", "10", kind=int, help="5-20"),
    EnvVar("RRF_K", "60", kind=int, help="10-100"),
    EnvVar("MAX_HOPS", "2", kind=int, help="1-3"),
    # --- App ---
    EnvVar("DEFAULT_TENANT_ID", "default"),
    EnvVar("CORS_ORIGINS", "http://localhost:8000"),
)

# Inclusive ranges from the hackathon spec, enforced at load time.
RANGES: dict[str, tuple[int, int]] = {
    "CHUNK_SIZE": (256, 1024),
    "TOP_K": (5, 20),
    "RRF_K": (10, 100),
    "MAX_HOPS": (1, 3),
}


def _parse_dotenv(path: Path) -> dict[str, str]:
    """Minimal KEY=VALUE parser. Values may contain '=' and ';' (connection strings)."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


def _coerce(var: EnvVar, raw: str) -> Any:
    if var.kind is str:
        return raw
    if var.kind is bool:  # bool("false") is True, so parse explicitly
        lowered = raw.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off", ""}:
            return False
        raise ValueError(f"{var.name}={raw!r} is not a valid boolean")
    try:
        return var.kind(raw)
    except ValueError as exc:
        raise ValueError(f"{var.name}={raw!r} is not a valid {var.kind.__name__}") from exc


class Settings:
    """Typed, validated view of the resolved configuration."""

    def __init__(self, typed: dict[str, Any], raw: dict[str, str]) -> None:
        self._typed = typed
        self._raw = raw

    def __getitem__(self, name: str) -> Any:
        return self._typed[name]

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        key = name.upper()
        if key in self._typed:
            return self._typed[key]
        raise AttributeError(name)

    def as_env(self) -> dict[str, str]:
        return dict(self._raw)


def load(environ: Mapping[str, str] | None = None) -> Settings:
    env = os.environ if environ is None else environ
    dotenv = _parse_dotenv(ENV_FILE)
    typed: dict[str, Any] = {}
    raw: dict[str, str] = {}
    errors: list[str] = []
    for var in SCHEMA:
        text = env.get(var.name) or dotenv.get(var.name) or var.default
        try:
            value = _coerce(var, text)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if var.name in RANGES:
            lo, hi = RANGES[var.name]
            if not lo <= value <= hi:
                errors.append(f"{var.name}={value} must be between {lo} and {hi}")
        typed[var.name] = value
        raw[var.name] = text
    if errors:
        raise ValueError("Invalid configuration:\n  " + "\n  ".join(errors))
    return Settings(typed, raw)


settings = load()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "--list"
    if mode == "--export-env":
        for name, value in settings.as_env().items():
            print(f"export {name}={shlex.quote(value)}")
    elif mode == "--list":
        for var in SCHEMA:
            print(f"{var.name}\t{'secret' if var.secret else 'plain'}")
    else:
        sys.exit("usage: config.py [--list | --export-env]")
