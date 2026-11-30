// Typed client for the FastAPI backend. Same origin in production; /api proxy in dev.
const BASE = import.meta.env.DEV ? "/api" : "";

export type Hyper = { chunk_size: number; top_k: number; rrf_k: number; max_hops: number };
export type Area = "healthcare" | "tax_kyc" | "grc";
export type Pipeline = "hybrid" | "graph";

export type Retrieved = {
  chunk_id: string;
  source: string;
  page: number;
  section: string;
  score: number;
  text: string;
  path: string;
};

export type ChatResult = {
  answer: string;
  refused: boolean;
  citations: string[];
  faithfulness: number | null;
  retrieved: Retrieved[];
  guard: { verdict: string; category: string | null; method: string | null };
  trace: { total_ms: number; stage_ms: Record<string, number>; tokens_request: number; bypassed: string[] };
};

export type Health = {
  status: string;
  storage_backend: string;
  llm_configured: boolean;
  embedder: string;
  reranker: string;
  cache: string;
  cache_ttl_seconds: number;
  indexed_chunks: number;
  graph_nodes: number;
};

export type GraphView = {
  nodes: { id: string; label: string; community: number; chunks: number }[];
  edges: { id: string; source: string; target: string; relation: string; source_id: string }[];
};

export type Workflow = { nodes: string[]; edges: [string, string, string?][] };

export type Drift = {
  samples: number;
  faithfulness_mean?: number | null;
  empty_retrieval_rate?: number;
  block_rate?: number;
  alerts: string[];
};

export type EvalResult = Record<
  Pipeline,
  {
    context_recall_at_k: number;
    faithfulness: number | null;
    multi_hop_accuracy: number | null;
    p95_latency_ms: number;
    tokens: number;
    questions: number;
  }
>;

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(BASE + path, {
    ...init,
    headers: init?.body && !(init.body instanceof FormData) ? { "Content-Type": "application/json" } : undefined,
  });
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
  return res.json() as Promise<T>;
}

export const api = {
  health: () => req<Health>("/health"),
  config: () => req<{ hyper: Hyper; areas: Record<Area, string> }>("/config"),
  chat: (body: unknown) => req<ChatResult>("/chat", { method: "POST", body: JSON.stringify(body) }),
  compare: (body: unknown) =>
    req<Record<Pipeline, ChatResult>>("/compare", { method: "POST", body: JSON.stringify(body) }),
  ingest: (files: File[], area: Area, chunkSize: number) => {
    const form = new FormData();
    files.forEach((f) => form.append("files", f));
    form.append("area", area);
    form.append("chunk_size", String(chunkSize));
    return req<{ files: number; chunks: number; triples: number }>("/ingest", { method: "POST", body: form });
  },
  graph: () => req<GraphView>("/graph"),
  workflow: () => req<Workflow>("/workflow"),
  kpis: () => req<{ drift: Drift; cache: { hits: number; misses: number }; tokens_total: number }>("/kpis"),
  traces: (limit = 50) =>
    req<{ traces: { ts: number; pipeline: string; guard_verdict: string; total_ms: number; faithfulness: number | null; alerts?: string[] }[] }>(
      `/observability/logs?limit=${limit}`,
    ),
  redteam: () =>
    req<{ total: number; attacks: number; asr: number; guardrail_precision: number }>("/redteam/run", { method: "POST" }),
  evalRun: (hyper: Hyper) =>
    req<{ results: EvalResult }>("/eval/run", { method: "POST", body: JSON.stringify({ hyper }) }),
};
