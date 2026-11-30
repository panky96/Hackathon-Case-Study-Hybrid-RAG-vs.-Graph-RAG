"""KPIs: Context Recall@K, Faithfulness, Multi-Hop accuracy, P95 latency, token cost.

Reads data/eval_qa.json. Each item: {"id", "question", "type": "single"|"multi", "area",
"gold_chunks": [chunk-id-substrings], "expected": "answer substring"}.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"


def load_qa() -> list[dict]:
    return json.loads((DATA_DIR / "eval_qa.json").read_text(encoding="utf-8"))


def recall_at_k(retrieved_ids: list[str], gold: list[str], k: int) -> float:
    """Share of gold facts (matched by substring against chunk ids/sources) found in the top-k."""
    if not gold:
        return 1.0
    top = retrieved_ids[:k]
    found = sum(1 for g in gold if any(g in rid for rid in top))
    return found / len(gold)


def p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return round(ordered[rank], 2)


def evaluate(service, qa: list[dict], *, hyper: dict, pipelines=("hybrid", "graph")) -> dict:
    out: dict[str, dict] = {}
    for pipeline in pipelines:
        recalls, faith, multi_hits, multi_total, latencies, tokens = [], [], 0, 0, [], 0
        for item in qa:
            res = service.chat(item["question"], pipeline=pipeline, area=item["area"],
                               tenant_id="default", hyper=hyper)
            ids = [r["chunk_id"] for r in res["retrieved"]]
            recalls.append(recall_at_k(ids, item.get("gold_chunks", []), hyper["top_k"]))
            if res["faithfulness"] is not None:
                faith.append(res["faithfulness"])
            if item.get("type") == "multi":
                multi_total += 1
                if item.get("expected", "").lower() in res["answer"].lower():
                    multi_hits += 1
            latencies.append(res["trace"]["total_ms"])
            tokens += res["trace"].get("tokens_request", 0)
        out[pipeline] = {
            "context_recall_at_k": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
            "faithfulness": round(sum(faith) / len(faith), 4) if faith else None,
            "multi_hop_accuracy": round(multi_hits / multi_total, 4) if multi_total else None,
            "p95_latency_ms": p95(latencies),
            "tokens": tokens,
            "questions": len(qa),
        }
    return out


def kpi_row(hyper: dict, results: dict, asr: float | None, note: str = "") -> str:
    """One markdown row for obsidian_vault/02-Benchmarks/kpi_log.md."""
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M")
    rows = []
    for pipeline, m in results.items():
        rows.append(
            f"| {stamp} | {pipeline} | {hyper['top_k']} | {hyper['rrf_k']} | {hyper['max_hops']} | {hyper['chunk_size']} "
            f"| {m['context_recall_at_k']} | {m['faithfulness']} | {m['multi_hop_accuracy']} "
            f"| {m['p95_latency_ms']} | {m['tokens']} | {asr if asr is not None else '-'} | {note} |"
        )
    return "\n".join(rows)
