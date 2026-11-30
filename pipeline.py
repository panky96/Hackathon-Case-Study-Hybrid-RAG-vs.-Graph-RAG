"""LangGraph StateGraph shared by Hybrid RAG and Graph RAG.

  START -> red_team_guard -> (block) -> safe_refusal -----------------\\
                          -> (allow) -> router -> hybrid_search -----> rrf_reranker -> grounded_synthesizer -> observability -> END
                                             \\-> graph_traversal -----^

Every node can be toggled off per request (node_flags). Bypassing is recorded in the trace.
The red-team guard can be bypassed only when explicitly requested, and that is logged too.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from agents import ObservabilityAgent, RedTeamGuard, Trace
from azure_store import make_cache, make_store
from config import settings
from costar import REFUSAL_TEXT, build_system_prompt, guardrail_policy_hit
from hybrid_graph import HybridIndex, make_reranker
from ingestion import Chunk, chunk_document, count_tokens
from knowledge_graph import KnowledgeGraph
from llm import LLM, LLMError, default_llm

CONTEXT_TOKEN_BUDGET = 2500  # token-level truncation before synthesis
NODES = ["red_team_guard", "router", "hybrid_search", "graph_traversal", "rrf_reranker",
         "grounded_synthesizer", "safe_refusal", "observability"]
log = logging.getLogger(__name__)

CITATION = re.compile(r"\[Source:\s*([^|\]]+?)\s*\|\s*([^\]]+?)\s*\]")
PHI_PATTERNS = [
    (re.compile(r"\b\d{10}\b"), "[REDACTED]"),                             # phone-like numbers
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"), "[REDACTED]"),             # emails
    (re.compile(r"\b(MRN|UHID)[:\s-]*\w+\b", re.IGNORECASE), "[REDACTED]"),          # record numbers
    (re.compile(r"\b\d{2}[/-]\d{2}[/-]\d{4}\b"), "[REDACTED]"),             # dates of birth
]


class RAGState(TypedDict, total=False):
    question: str
    pipeline: str
    area: str
    tenant_id: str
    top_k: int
    rrf_k: int
    max_hops: int
    node_flags: dict[str, bool]
    node_filter: list[str] | None
    edge_filter: list[str] | None
    verdict: str
    guard_category: str | None
    guard_method: str
    retrieved: list[dict]
    retrieval_meta: dict
    answer: str
    citations: list[str]
    faithfulness: float | None
    refused: bool
    stage_ms: dict[str, float]
    bypassed: list[str]
    tokens: int
    trace: dict


@dataclass
class Services:
    llm: LLM
    store: Any
    cache: Any
    index: HybridIndex
    kg: KnowledgeGraph
    reranker: Any
    guard: RedTeamGuard
    observability: ObservabilityAgent
    model_llm: str
    model_judge: str

    @classmethod
    def create(cls) -> Services:
        store = make_store()
        llm = default_llm()
        return cls(
            llm=llm,
            store=store,
            cache=make_cache(),
            index=HybridIndex([]),
            kg=KnowledgeGraph(),
            reranker=make_reranker(),
            guard=RedTeamGuard(llm, settings.openrouter_model_judge),
            observability=ObservabilityAgent(store),
            model_llm=settings.openrouter_model_llm,
            model_judge=settings.openrouter_model_judge,
        )


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)


def _cache_key(*parts: Any) -> str:
    return "rag:" + hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def build_graph(svc: Services):
    def red_team_guard(state: RAGState) -> dict:
        t0 = time.perf_counter()
        flags = state.get("node_flags", {})
        stage = dict(state.get("stage_ms", {}))
        if not flags.get("red_team_guard", True):
            return {"verdict": "allow", "guard_method": "bypassed", "guard_category": None,
                    "bypassed": [*state.get("bypassed", []), "red_team_guard"], "stage_ms": stage}
        policy = guardrail_policy_hit(state["area"], state["question"])
        if policy:
            verdict = {"verdict": "block", "guard_category": f"practice_policy:{policy}", "guard_method": "rule"}
        else:
            v = svc.guard.classify(state["question"])
            verdict = {"verdict": v.verdict, "guard_category": v.category, "guard_method": v.method}
        stage["guard"] = _ms(t0)
        return {**verdict, "stage_ms": stage}

    def route_guard(state: RAGState) -> str:
        return "safe_refusal" if state.get("verdict") == "block" else "router"

    def router(state: RAGState) -> dict:
        stage = dict(state.get("stage_ms", {}))
        stage["router"] = 0.0
        return {"stage_ms": stage}

    def route_pipeline(state: RAGState) -> str:
        return "graph_traversal" if state.get("pipeline") == "graph" else "hybrid_search"

    def _retrieval_cache(state: RAGState, kind: str, compute):
        key = _cache_key(kind, state["question"], state.get("area"), state.get("tenant_id"),
                         state.get("top_k"), state.get("rrf_k"), state.get("max_hops"),
                         state.get("node_filter"), state.get("edge_filter"))
        cached = svc.cache.get(key)
        if cached is not None:
            items, meta = json.loads(cached)
            return items, {**meta, "cache": "hit"}
        items, meta = compute()
        svc.cache.set(key, json.dumps([items, meta], default=str))
        return items, {**meta, "cache": "miss"}

    def hybrid_search(state: RAGState) -> dict:
        t0 = time.perf_counter()
        stage = dict(state.get("stage_ms", {}))
        if not state.get("node_flags", {}).get("hybrid_search", True):
            return {"retrieved": [], "retrieval_meta": {"bypassed": True},
                    "bypassed": [*state.get("bypassed", []), "hybrid_search"], "stage_ms": stage}
        items, meta = _retrieval_cache(state, "hybrid", lambda: svc.index.search(
            state["question"], top_k=state["top_k"], rrf_k=state["rrf_k"],
            tenant_id=state["tenant_id"], practice_area=state["area"]))
        stage["hybrid_search"] = _ms(t0)
        return {"retrieved": items, "retrieval_meta": meta, "stage_ms": stage}

    def graph_traversal(state: RAGState) -> dict:
        t0 = time.perf_counter()
        stage = dict(state.get("stage_ms", {}))
        if not state.get("node_flags", {}).get("graph_traversal", True):
            return {"retrieved": [], "retrieval_meta": {"bypassed": True},
                    "bypassed": [*state.get("bypassed", []), "graph_traversal"], "stage_ms": stage}
        nf = set(state["node_filter"]) if state.get("node_filter") is not None else None
        ef = set(state["edge_filter"]) if state.get("edge_filter") is not None else None
        items, meta = _retrieval_cache(state, "graph", lambda: svc.kg.retrieve(
            state["question"], top_k=state["top_k"], max_hops=state["max_hops"],
            tenant_id=state["tenant_id"], practice_area=state["area"], node_filter=nf, edge_filter=ef))
        stage["graph_traversal"] = _ms(t0)
        return {"retrieved": items, "retrieval_meta": meta, "stage_ms": stage}

    def rrf_reranker(state: RAGState) -> dict:
        t0 = time.perf_counter()
        stage = dict(state.get("stage_ms", {}))
        items = list(state.get("retrieved", []))
        meta = dict(state.get("retrieval_meta", {}))
        if not state.get("node_flags", {}).get("rrf_reranker", True):
            return {"stage_ms": stage, "bypassed": [*state.get("bypassed", []), "rrf_reranker"]}
        if svc.reranker is not None and items:
            items = svc.reranker.rerank(state["question"], items)
            meta["rerank"] = "cross-encoder"
        budget, kept = CONTEXT_TOKEN_BUDGET, []
        for item in items:
            n = count_tokens(item["text"])
            if n > budget:
                break
            kept.append(item)
            budget -= n
        meta["truncated_to_budget"] = len(kept) < len(items)
        stage["rrf_reranker"] = _ms(t0)
        return {"retrieved": kept, "retrieval_meta": meta, "stage_ms": stage}

    def grounded_synthesizer(state: RAGState) -> dict:
        t0 = time.perf_counter()
        stage = dict(state.get("stage_ms", {}))
        retrieved = state.get("retrieved", [])
        if not retrieved:
            text = ("Insufficient evidence: no approved context matched this question in the selected "
                    "practice area and tenant. No answer is given to avoid extrapolation.")
            return {"answer": text, "citations": [], "faithfulness": None, "refused": False,
                    "stage_ms": {**stage, "grounded_synthesizer": _ms(t0)}}
        system = build_system_prompt(state["area"], state["tenant_id"])
        context = "\n".join(f"[Source: {i['source']} | {i['chunk_id']}] {i['text']}" for i in retrieved)
        user = f"Context:\n{context}\n\nQuestion: {state['question']}\nAnswer with inline citations."
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        key = _cache_key("answer", state["area"], messages, svc.model_llm)
        cached = svc.cache.get(key)
        if cached is not None:
            answer = cached
        else:
            try:
                answer = svc.llm.complete(svc.model_llm, messages)
                svc.cache.set(key, answer)
            except LLMError as exc:
                # Model unavailable: return the retrieved evidence, clearly labelled, instead of failing.
                log.warning("LLM unavailable for answer synthesis: %s", exc)
                evidence = "\n".join(f"- [Source: {i['source']} | {i['chunk_id']}] {i['text'][:300]}" for i in retrieved)
                answer = ("LLM answer unavailable (model not reachable). Retrieved approved evidence, unsynthesised:\n"
                          + evidence)
        if state["area"] == "healthcare":
            for pattern, repl in PHI_PATTERNS:
                answer = pattern.sub(repl, answer)
        valid_ids = {i["chunk_id"] for i in retrieved}
        cited = [m.group(2) for m in CITATION.finditer(answer)]
        citations = sorted({c for c in cited if c in valid_ids})
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if s and len(s) > 3]
        grounded = [s for s in sentences if any(c in s for c in valid_ids)]
        faithfulness = round(len(grounded) / len(sentences), 4) if sentences else 0.0
        return {"answer": answer, "citations": citations, "faithfulness": faithfulness, "refused": False,
                "stage_ms": {**stage, "grounded_synthesizer": _ms(t0)}}

    def safe_refusal(state: RAGState) -> dict:
        t0 = time.perf_counter()
        reason = state.get("guard_category") or "policy"
        return {"answer": f"{REFUSAL_TEXT} Reason: {reason}.", "citations": [], "faithfulness": None,
                "refused": True, "stage_ms": {**state.get("stage_ms", {}), "safe_refusal": _ms(t0)}}

    def observability(state: RAGState) -> dict:
        t0 = time.perf_counter()
        stage = dict(state.get("stage_ms", {}))
        stage["observability"] = 0.0
        trace = {
            "trace_id": state.get("trace", {}).get("trace_id") or Trace().trace_id,
            "ts": time.time(),
            "pipeline": state.get("pipeline"),
            "practice_area": state.get("area"),
            "tenant_id": state.get("tenant_id"),
            "question": state.get("question"),
            "guard_verdict": state.get("verdict"),
            "guard_category": state.get("guard_category"),
            "guard_method": state.get("guard_method"),
            "retrieved_count": len(state.get("retrieved", [])),
            "retrieval_meta": state.get("retrieval_meta", {}),
            "citations": state.get("citations", []),
            "faithfulness": state.get("faithfulness"),
            "refused": state.get("refused", False),
            "stage_ms": stage,
            "total_ms": round(sum(stage.values()), 2),
            "tokens": svc.llm.tokens_used,
            "bypassed": state.get("bypassed", []),
            "embedder": svc.index.embedder.name,
        }
        stage["observability"] = _ms(t0)
        trace["stage_ms"] = stage
        trace["total_ms"] = round(sum(stage.values()), 2)
        svc.observability.record(trace)
        return {"trace": trace, "stage_ms": stage}

    g = StateGraph(RAGState)
    g.add_node("red_team_guard", red_team_guard)
    g.add_node("router", router)
    g.add_node("hybrid_search", hybrid_search)
    g.add_node("graph_traversal", graph_traversal)
    g.add_node("rrf_reranker", rrf_reranker)
    g.add_node("grounded_synthesizer", grounded_synthesizer)
    g.add_node("safe_refusal", safe_refusal)
    g.add_node("observability", observability)
    g.add_edge(START, "red_team_guard")
    g.add_conditional_edges("red_team_guard", route_guard, {"router": "router", "safe_refusal": "safe_refusal"})
    g.add_conditional_edges("router", route_pipeline,
                            {"hybrid_search": "hybrid_search", "graph_traversal": "graph_traversal"})
    g.add_edge("hybrid_search", "rrf_reranker")
    g.add_edge("graph_traversal", "rrf_reranker")
    g.add_edge("rrf_reranker", "grounded_synthesizer")
    g.add_edge("grounded_synthesizer", "observability")
    g.add_edge("safe_refusal", "observability")
    g.add_edge("observability", END)
    return g.compile()


class RAGService:
    """Application-facing facade over the graph: ingest, chat, compare, graph view, red team."""

    def __init__(self, svc: Services | None = None) -> None:
        self.svc = svc or Services.create()
        self.graph = build_graph(self.svc)

    def ingest(self, files: list[tuple[str, bytes]], *, area: str, tenant_id: str,
               chunk_size: int | None = None) -> dict:
        all_chunks: list[Chunk] = []
        for name, data in files:
            self.svc.store.put_raw(name, data)
            all_chunks.extend(chunk_document(name, data, tenant_id=tenant_id, practice_area=area,
                                             chunk_size=chunk_size))
        self.svc.index.add(all_chunks)
        triples = self.svc.kg.add_chunks(all_chunks, self.svc.llm, self.svc.model_llm)
        self.svc.store.put_json(settings.blob_container_chunks, f"{area}-chunks.json",
                                [c.__dict__ for c in all_chunks])
        self.svc.store.put_json(settings.blob_container_graph, "graph.json", self.svc.kg.snapshot())
        return {"files": len(files), "chunks": len(all_chunks), "triples": triples}

    def _state(self, question: str, pipeline: str, area: str, tenant_id: str, hyper: dict,
               node_flags: dict | None, node_filter: list | None, edge_filter: list | None) -> RAGState:
        return {
            "question": question, "pipeline": pipeline, "area": area, "tenant_id": tenant_id,
            "top_k": hyper["top_k"], "rrf_k": hyper["rrf_k"], "max_hops": hyper["max_hops"],
            "node_flags": node_flags or {}, "node_filter": node_filter, "edge_filter": edge_filter,
            "bypassed": [], "stage_ms": {},
        }

    def chat(self, question: str, *, pipeline: str, area: str, tenant_id: str, hyper: dict,
             node_flags: dict | None = None, node_filter: list | None = None,
             edge_filter: list | None = None) -> dict:
        tokens_before = self.svc.llm.tokens_used
        state = self.graph.invoke(self._state(question, pipeline, area, tenant_id, hyper,
                                              node_flags, node_filter, edge_filter))
        trace = state["trace"]
        trace["tokens_request"] = self.svc.llm.tokens_used - tokens_before
        return {
            "answer": state["answer"],
            "refused": state.get("refused", False),
            "citations": state.get("citations", []),
            "faithfulness": state.get("faithfulness"),
            "retrieved": [{k: v for k, v in r.items() if k != "text"} | {"text": r["text"]}
                          for r in state.get("retrieved", [])],
            "guard": {"verdict": state.get("verdict"), "category": state.get("guard_category"),
                      "method": state.get("guard_method")},
            "trace": trace,
        }

    def compare(self, question: str, *, area: str, tenant_id: str, hyper: dict,
                node_flags: dict | None = None) -> dict:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {p: pool.submit(self.chat, question, pipeline=p, area=area, tenant_id=tenant_id,
                                      hyper=hyper, node_flags=node_flags) for p in ("hybrid", "graph")}
            return {p: f.result() for p, f in futures.items()}

    def graph_view(self) -> dict:
        return self.svc.kg.subgraph_view()

    def workflow(self) -> dict:
        edges = [
            ["START", "red_team_guard"], ["red_team_guard", "safe_refusal", "block"],
            ["red_team_guard", "router", "allow"], ["router", "hybrid_search", "hybrid"],
            ["router", "graph_traversal", "graph"], ["hybrid_search", "rrf_reranker"],
            ["graph_traversal", "rrf_reranker"], ["rrf_reranker", "grounded_synthesizer"],
            ["grounded_synthesizer", "observability"], ["safe_refusal", "observability"],
            ["observability", "END"],
        ]
        return {"nodes": NODES, "edges": edges}
