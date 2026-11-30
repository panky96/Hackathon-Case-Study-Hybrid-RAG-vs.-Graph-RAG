"""Graph RAG: entity-triple extraction, canonical entities, communities, multi-hop retrieval.

Each chunk is sent to the LLM once for triples shaped {"head","relation","tail","source_id"}.
Entity names are canonicalised (case, punctuation, aliases such as acronyms) so synonyms map to
one node. Bi-directional pointers link nodes to chunks and edges to their source chunk.
"""

from __future__ import annotations

import logging
import re

import networkx as nx

from config import settings
from ingestion import Chunk
from llm import LLM, LLMError, parse_json

log = logging.getLogger(__name__)

# Alias table: acronym or synonym -> canonical label. Extend per corpus in config-managed data.
ALIASES: dict[str, str] = {
    "tds": "tax deducted at source",
    "tcs": "tax collected at source",
    "kyc": "know your customer",
    "aml": "anti money laundering",
    "cbdt": "central board of direct taxes",
    "cbic": "central board of indirect taxes and customs",
    "rbi": "reserve bank of india",
    "phi": "protected health information",
    "soc2": "soc 2",
    "iso27001": "iso 27001",
}

TRIPLE_PROMPT = (
    "Extract knowledge triples from the text below. Return ONLY a JSON object of the form "
    '{{"triples": [{{"head": ..., "relation": ..., "tail": ...}}]}}. Use short noun phrases for head and tail '
    "and an UPPER_SNAKE relation.\n\n"
    "Text [Source: {source_id}]:\n{text}"
)


def canonical(name: str) -> str:
    key = re.sub(r"[^a-z0-9 ]+", " ", name.lower()).split()
    joined = " ".join(key)
    return ALIASES.get(joined, joined)


def node_id(label: str) -> str:
    return "ent:" + canonical(label).replace(" ", "_")


def extract_triples(chunk: Chunk, llm: LLM, model: str) -> list[dict]:
    try:
        raw = llm.complete(
            model,
            [{"role": "user", "content": TRIPLE_PROMPT.format(source_id=chunk.chunk_id, text=chunk.text)}],
            json_mode=True,
        )
    except LLMError as exc:  # model unavailable: keep vector/BM25 retrieval working, skip graph triples
        log.warning("triple extraction skipped for %s: %s", chunk.chunk_id, exc)
        return []
    try:
        items = parse_json(raw)
    except (LLMError, ValueError):
        return []
    if isinstance(items, dict):
        items = items.get("triples", [])
    triples = []
    for t in items if isinstance(items, list) else []:
        if not isinstance(t, dict) or not {"head", "relation", "tail"} <= set(t):
            continue
        triples.append(
            {
                "head": str(t["head"]).strip(),
                "relation": str(t["relation"]).strip().upper().replace(" ", "_"),
                "tail": str(t["tail"]).strip(),
                "source_id": chunk.chunk_id,
            }
        )
    return triples


class KnowledgeGraph:
    def __init__(self) -> None:
        self.g = nx.MultiDiGraph()
        self.chunks: dict[str, Chunk] = {}
        self.communities: dict[str, int] = {}

    # ---- build ----
    def add_chunks(self, chunks: list[Chunk], llm: LLM, model: str) -> int:
        added = 0
        for chunk in chunks:
            self.chunks[chunk.chunk_id] = chunk
            for t in extract_triples(chunk, llm, model):
                h, tl = node_id(t["head"]), node_id(t["tail"])
                for nid, label in ((h, t["head"]), (tl, t["tail"])):
                    if not self.g.has_node(nid):
                        self.g.add_node(nid, label=canonical(label), chunk_ids=set())
                    self.g.nodes[nid]["chunk_ids"].add(chunk.chunk_id)  # node -> chunk pointer
                self.g.add_edge(h, tl, relation=t["relation"], source_id=t["source_id"],
                                edge_id=f"{h}|{t['relation']}|{tl}|{t['source_id']}")
                chunk.entities.extend([h, tl])  # chunk -> node pointer
                added += 1
        self._communities()
        return added

    def _communities(self) -> None:
        if self.g.number_of_nodes() == 0:
            return
        from networkx.algorithms.community import louvain_communities

        groups = louvain_communities(self.g.to_undirected(), seed=42)
        self.communities = {n: i for i, grp in enumerate(groups) for n in grp}
        for n, cid in self.communities.items():
            self.g.nodes[n]["community"] = cid

    # ---- query ----
    def seed_nodes(self, query: str, limit: int) -> list[str]:
        q = canonical(query)
        hits = [n for n, d in self.g.nodes(data=True) if d["label"] and d["label"] in q]
        hits.sort(key=lambda n: -len(self.g.nodes[n]["label"]))  # longest label first
        return hits[:limit]

    def traverse(self, seeds: list[str], max_hops: int, node_filter: set[str] | None = None,
                 edge_filter: set[str] | None = None) -> dict[str, int]:
        """BFS over the undirected view. Returns {node: hop_distance}. Filters restrict the subgraph."""
        dist: dict[str, int] = {}
        frontier = [s for s in seeds if node_filter is None or s in node_filter]
        for s in frontier:
            dist[s] = 0
        for hop in range(1, max_hops + 1):
            nxt = []
            for n in frontier:
                for _, m, data in self.g.out_edges(n, data=True):
                    nxt.append((m, data))
                for m, _, data in self.g.in_edges(n, data=True):
                    nxt.append((m, data))
            new_frontier = []
            for m, data in nxt:
                if m in dist or (node_filter is not None and m not in node_filter):
                    continue
                if edge_filter is not None and data["edge_id"] not in edge_filter:
                    continue
                dist[m] = hop
                new_frontier.append(m)
            frontier = new_frontier
            if not frontier:
                break
        return dist

    def retrieve(self, query: str, *, top_k: int, max_hops: int, tenant_id: str | None = None,
                 practice_area: str | None = None, node_filter: set[str] | None = None,
                 edge_filter: set[str] | None = None) -> tuple[list[dict], dict]:
        seeds = self.seed_nodes(query, limit=top_k)
        dist = self.traverse(seeds, max_hops, node_filter, edge_filter)
        chunk_scores: dict[str, float] = {}
        chunk_nodes: dict[str, set[str]] = {}
        for n, hop in dist.items():
            for cid in self.g.nodes[n]["chunk_ids"]:
                chunk = self.chunks[cid]
                if tenant_id and chunk.tenant_id not in (tenant_id, "*"):
                    continue
                if practice_area and chunk.practice_area != practice_area:
                    continue
                chunk_scores[cid] = chunk_scores.get(cid, 0.0) + 1.0 / (1 + hop)
                chunk_nodes.setdefault(cid, set()).add(n)
        ranked = sorted(chunk_scores, key=lambda c: -chunk_scores[c])[:top_k]
        items = []
        for cid in ranked:
            c = self.chunks[cid]
            items.append(
                {
                    "chunk_id": cid,
                    "source": c.source,
                    "page": c.page,
                    "section": c.section,
                    "text": c.text,
                    "score": round(chunk_scores[cid], 6),
                    "node_ids": sorted(chunk_nodes[cid]),
                    "path": "graph",
                }
            )
        return items, {"seeds": seeds, "nodes_visited": len(dist), "max_hops": max_hops}

    # ---- introspection for the UI ----
    def subgraph_view(self, limit: int = 300) -> dict:
        nodes = [
            {"id": n, "label": d["label"], "community": d.get("community", 0), "chunks": len(d["chunk_ids"])}
            for n, d in list(self.g.nodes(data=True))[:limit]
        ]
        keep = {n["id"] for n in nodes}
        edges = [
            {"id": d["edge_id"], "source": u, "target": v, "relation": d["relation"], "source_id": d["source_id"]}
            for u, v, d in self.g.edges(data=True)
            if u in keep and v in keep
        ]
        return {"nodes": nodes, "edges": edges}

    def snapshot(self) -> dict:
        """Serializable graph for Blob 'graph-snapshots/'."""
        data = nx.node_link_data(self.g, edges="edges")
        for n in data["nodes"]:
            n["chunk_ids"] = sorted(n.get("chunk_ids", []))
        return data


def default_model() -> str:
    return settings.openrouter_model_llm
