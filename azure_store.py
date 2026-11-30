"""Persistence and caching behind one interface.

STORAGE_BACKEND=azure  -> Azure Blob (raw-docs, parsed-chunks, graph-snapshots),
                          Cosmos DB NoSQL (chunks + vectors, graph, traces), Azure Cache for Redis.
STORAGE_BACKEND=local  -> JSON files under LOCAL_DATA_DIR, and an in-process TTL cache.

Redis is used for query embeddings, LLM completions and hot graph hops, with TTL =
CACHE_TTL_SECONDS (default 2 hours). If Redis is not configured the in-process TTL cache is used.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

from config import settings

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- cache ----
class TTLCache:
    """In-process fallback with the same interface as RedisCache."""

    def __init__(self, ttl: int) -> None:
        self.ttl = ttl
        self._data: dict[str, tuple[float, str]] = {}
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> str | None:
        with self._lock:
            item = self._data.get(key)
            if item and item[0] > time.time():
                self.hits += 1
                return item[1]
            self._data.pop(key, None)
            self.misses += 1
            return None

    def set(self, key: str, value: str) -> None:
        with self._lock:
            self._data[key] = (time.time() + self.ttl, value)


class RedisCache(TTLCache):
    def __init__(self, url: str, ttl: int) -> None:
        import redis

        super().__init__(ttl)
        self._client = redis.Redis.from_url(url, decode_responses=True, socket_timeout=2)

    def get(self, key: str) -> str | None:
        value = self._client.get(key)
        if value is None:
            self.misses += 1
        else:
            self.hits += 1
        return value

    def set(self, key: str, value: str) -> None:
        self._client.set(key, value, ex=self.ttl)


def make_cache() -> TTLCache:
    if settings.redis_url:
        try:
            cache = RedisCache(settings.redis_url, settings.cache_ttl_seconds)
            cache._client.ping()
            return cache
        except Exception as exc:  # noqa: BLE001 - any Redis failure degrades to in-process cache
            log.warning("Redis unavailable, using in-process cache: %s", exc)
    return TTLCache(settings.cache_ttl_seconds)


# ---------------------------------------------------------- document store ----
class DocumentStore:
    """Raw files, parsed chunks, graph snapshots, traces. Local or Azure."""

    def put_raw(self, name: str, data: bytes) -> str: ...
    def put_json(self, container: str, name: str, payload: Any) -> None: ...
    def get_json(self, container: str, name: str) -> Any | None: ...
    def append_trace(self, trace: dict) -> None: ...
    def recent_traces(self, limit: int = 500) -> list[dict]: ...


class LocalStore(DocumentStore):
    def __init__(self, root: str) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, container: str, name: str) -> Path:
        path = self.root / container / name
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def put_raw(self, name: str, data: bytes) -> str:
        path = self._path(settings.blob_container_raw, name)
        path.write_bytes(data)
        return str(path)

    def put_json(self, container: str, name: str, payload: Any) -> None:
        self._path(container, name).write_text(json.dumps(payload, default=str), encoding="utf-8")

    def get_json(self, container: str, name: str) -> Any | None:
        path = self._path(container, name)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def append_trace(self, trace: dict) -> None:
        with self._path("traces", "traces.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(trace, default=str) + "\n")

    def recent_traces(self, limit: int = 500) -> list[dict]:
        path = self._path("traces", "traces.jsonl")
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()[-limit:]
        return [json.loads(line) for line in lines]


class AzureStore(DocumentStore):
    """Blob for files and snapshots; Cosmos DB NoSQL for traces (partitioned by tenant_id)."""

    def __init__(self) -> None:
        from azure.cosmos import CosmosClient
        from azure.storage.blob import BlobServiceClient

        self._blob = BlobServiceClient.from_connection_string(settings.azure_storage_connection_string)
        self._cosmos = CosmosClient(settings.cosmos_endpoint, credential=settings.cosmos_key)
        db = self._cosmos.get_database_client(settings.cosmos_database)
        self._traces = db.get_container_client(settings.cosmos_container_traces)

    def put_raw(self, name: str, data: bytes) -> str:
        client = self._blob.get_blob_client(settings.blob_container_raw, name)
        client.upload_blob(data, overwrite=True)
        return f"{settings.blob_container_raw}/{name}"

    def put_json(self, container: str, name: str, payload: Any) -> None:
        self._blob.get_blob_client(container, name).upload_blob(
            json.dumps(payload, default=str).encode("utf-8"), overwrite=True
        )

    def get_json(self, container: str, name: str) -> Any | None:
        from azure.core.exceptions import ResourceNotFoundError

        try:
            data = self._blob.get_blob_client(container, name).download_blob().readall()
        except ResourceNotFoundError:
            return None
        return json.loads(data)

    def append_trace(self, trace: dict) -> None:
        self._traces.upsert_item({**trace, "id": trace["trace_id"], "tenant_id": trace.get("tenant_id", "default")})

    def recent_traces(self, limit: int = 500) -> list[dict]:
        query = "SELECT TOP @n * FROM c ORDER BY c._ts DESC"
        return list(self._traces.query_items(query, parameters=[{"name": "@n", "value": limit}],
                                             enable_cross_partition_query=True))


def make_store() -> DocumentStore:
    if settings.storage_backend == "azure":
        return AzureStore()
    return LocalStore(settings.local_data_dir)
