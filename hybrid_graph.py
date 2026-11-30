"""Hybrid RAG index: dense embeddings + BM25, fused with Reciprocal Rank Fusion.

Metadata filters (tenant_id, practice_area) are applied before ranking, so RBAC and practice-area
scope cannot be bypassed by ranking quirks. The optional cross-encoder reranks the fused list.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from rank_bm25 import BM25Okapi

from config import settings
from ingestion import Chunk

log = logging.getLogger(__name__)

_WORD = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


# ------------------------------------------------------------ embeddings ----
class HashEmbedder:
    """Offline, deterministic feature-hashing embedder. Used when BGE is unavailable."""

    name = "hash-768"
    dims = 768

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dims), dtype=np.float32)
        for row, text in enumerate(texts):
            toks = tokenize(text)
            grams = toks + [a + "_" + b for a, b in pairwise(toks)]
            for g in grams:
                h = int(hashlib.md5(g.encode()).hexdigest(), 16)
                out[row, h % self.dims] += 1.0 if (h >> 1) & 1 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)


class BGEEmbedder:
    name = settings.embedding_model
    dims = 768

    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(settings.embedding_model)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._model.encode(texts, normalize_embeddings=True), dtype=np.float32)


def make_embedder():
    if settings.embedding_backend == "bge":
        try:
            return BGEEmbedder()
        except Exception as exc:  # noqa: BLE001 - model may be unavailable offline
            log.warning("BGE embedder unavailable, using hash embedder: %s", exc)
    return HashEmbedder()


class CrossEncoderReranker:
    def __init__(self) -> None:
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(settings.reranker_model)

    def rerank(self, query: str, items: list[dict]) -> list[dict]:
        scores = self._model.predict([(query, i["text"]) for i in items])
        for item, score in zip(items, scores):
            item["rerank_score"] = float(score)
        return sorted(items, key=lambda i: i["rerank_score"], reverse=True)


def make_reranker():
    if not settings.rerank_enabled:
        return None
    try:
        return CrossEncoderReranker()
    except Exception as exc:  # noqa: BLE001 - reranker optional; RRF order is used
        log.warning("Cross-encoder unavailable, using RRF order: %s", exc)
        return None


# ------------------------------------------------------------- index -------
@dataclass
class Hit:
    chunk: Chunk
    dense_rank: int | None
    bm25_rank: int | None
    score: float


def rrf_fuse(rankings: list[list[int]], rrf_k: int) -> dict[int, float]:
    """Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (rrf_k + rank)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (rrf_k + rank)
    return scores


class HybridIndex:
    def __init__(self, chunks: Iterable[Chunk], embedder=None) -> None:
        self.chunks: list[Chunk] = list(chunks)
        self.embedder = embedder or make_embedder()
        texts = [c.text for c in self.chunks]
        self.vectors = self.embedder.embed(texts) if texts else np.zeros((0, self.embedder.dims))
        self.bm25 = BM25Okapi([tokenize(t) for t in texts]) if texts else None

    def add(self, new_chunks: list[Chunk]) -> None:
        if not new_chunks:
            return
        self.chunks.extend(new_chunks)
        vecs = self.embedder.embed([c.text for c in new_chunks])
        self.vectors = np.vstack([self.vectors, vecs]) if len(self.vectors) else vecs
        self.bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks])

    def _allowed(self, tenant_id: str | None, practice_area: str | None, chunk_ids: set[str] | None) -> list[int]:
        keep = []
        for idx, c in enumerate(self.chunks):
            if tenant_id and c.tenant_id not in (tenant_id, "*"):
                continue  # RBAC: other tenants never reach ranking
            if practice_area and c.practice_area != practice_area:
                continue
            if chunk_ids is not None and c.chunk_id not in chunk_ids:
                continue
            keep.append(idx)
        return keep

    def search(
        self,
        query: str,
        *,
        top_k: int,
        rrf_k: int,
        tenant_id: str | None = None,
        practice_area: str | None = None,
        chunk_ids: set[str] | None = None,
        reranker=None,
    ) -> tuple[list[dict], dict]:
        allowed = self._allowed(tenant_id, practice_area, chunk_ids)
        if not allowed or self.bm25 is None:
            return [], {"candidates": 0, "rerank": "none"}
        pool = max(top_k * 4, top_k)

        q_vec = self.embedder.embed([query])[0]
        dense_scores = self.vectors[allowed] @ q_vec
        dense_order = [allowed[i] for i in np.argsort(-dense_scores)[:pool]]

        bm_all = self.bm25.get_scores(tokenize(query))
        bm_order = sorted(allowed, key=lambda i: -bm_all[i])[:pool]
        bm_order = [i for i in bm_order if bm_all[i] > 0]

        fused = rrf_fuse([dense_order, bm_order], rrf_k)
        ranked = sorted(fused, key=lambda i: -fused[i])[:top_k]
        dense_rank = {i: r for r, i in enumerate(dense_order, 1)}
        bm_rank = {i: r for r, i in enumerate(bm_order, 1)}

        items = []
        for idx in ranked:
            c = self.chunks[idx]
            items.append(
                {
                    "chunk_id": c.chunk_id,
                    "source": c.source,
                    "page": c.page,
                    "section": c.section,
                    "text": c.text,
                    "score": round(fused[idx], 6),
                    "dense_rank": dense_rank.get(idx),
                    "bm25_rank": bm_rank.get(idx),
                    "path": "hybrid",
                }
            )
        rerank_mode = "rrf-only"
        if reranker is not None and items:
            items = reranker.rerank(query, items)
            rerank_mode = "cross-encoder"
        return items, {"candidates": len(allowed), "rerank": rerank_mode, "embedder": self.embedder.name}
