import { useState } from "react";
import { api, type ChatResult, type Pipeline } from "../api";
import type { Shared } from "../App";
import { Badge, Button, Card, cx } from "../ui";

const SAMPLE = [
  "What is the revised TDS threshold for senior citizens?",
  "The TDS circular relies on PAN verification; which KYC directive governs it and when did it take effect?",
];

export default function CompareTab({ shared }: { shared: Shared }) {
  const [question, setQuestion] = useState(SAMPLE[1]);
  const [busy, setBusy] = useState(false);
  const [results, setResults] = useState<Record<Pipeline, ChatResult> | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function run() {
    setBusy(true);
    setError(null);
    try {
      setResults(await api.compare({ question, area: shared.area, hyper: shared.hyper, node_flags: shared.nodeFlags }));
    } catch (e) {
      setError(e instanceof Error ? e.message : "comparison failed");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="grid gap-4">
      <Card title="Identical query, both pipelines">
        <form className="flex flex-col gap-2 sm:flex-row" onSubmit={(e) => { e.preventDefault(); run(); }}>
          <label className="sr-only" htmlFor="cmp-q">Comparison question</label>
          <input
            id="cmp-q"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            className="min-h-11 flex-1 rounded-xl border border-line bg-white px-3 text-sm outline-none focus:ring-2 focus:ring-indigo-300"
          />
          <Button type="submit" disabled={busy || !question.trim()}>{busy ? "Running both…" : "Compare"}</Button>
        </form>
        <div className="mt-3 flex flex-wrap gap-2">
          {SAMPLE.map((s) => (
            <button key={s} onClick={() => setQuestion(s)} className="min-h-11 rounded-full bg-white px-3 text-xs text-muted ring-1 ring-line hover:bg-slate-50">
              {s.length > 60 ? s.slice(0, 60) + "…" : s}
            </button>
          ))}
        </div>
        {error && <p className="mt-2 text-sm text-red-600">{error}</p>}
      </Card>

      {results && (
        <div className="grid gap-4 md:grid-cols-2">
          {(["hybrid", "graph"] as Pipeline[]).map((p) => {
            const r = results[p];
            return (
              <Card
                key={p}
                title={p === "hybrid" ? "Hybrid RAG (BM25 + dense + RRF)" : "Graph RAG (entities + multi-hop)"}
                actions={<Badge tone={r.refused ? "bad" : "ok"}>{r.refused ? "Blocked" : "Answered"}</Badge>}
              >
                <div className="grid grid-cols-3 gap-2 text-center">
                  <Metric label="Faithfulness" value={r.faithfulness != null ? r.faithfulness.toFixed(2) : "–"} />
                  <Metric label="P95 (this run)" value={`${Math.round(r.trace.total_ms)} ms`} />
                  <Metric label="Tokens" value={String(r.trace.tokens_request)} />
                </div>
                <div className={cx("mt-4 whitespace-pre-wrap rounded-xl bg-white p-3 text-sm leading-relaxed ring-1 ring-line")}>
                  {r.answer}
                </div>
                <h3 className="mt-4 text-xs font-semibold uppercase tracking-wide text-muted">
                  Retrieved contexts ({r.retrieved.length})
                </h3>
                <ul className="mt-2 grid gap-2">
                  {r.retrieved.map((c) => (
                    <li key={c.chunk_id} className="rounded-xl border border-line bg-white p-2.5">
                      <p className="text-xs font-medium text-accent">[Source: {c.source} | {c.chunk_id}]</p>
                      <p className="mt-1 line-clamp-3 text-xs text-muted">{c.text}</p>
                    </li>
                  ))}
                </ul>
              </Card>
            );
          })}
        </div>
      )}
    </div>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl bg-indigo-50/60 px-2 py-2">
      <p className="text-sm font-semibold text-ink">{value}</p>
      <p className="text-[11px] text-muted">{label}</p>
    </div>
  );
}
