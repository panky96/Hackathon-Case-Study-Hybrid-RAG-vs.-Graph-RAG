import { useEffect, useState } from "react";
import { api, type Drift, type EvalResult } from "../api";
import type { Shared } from "../App";
import { Badge, Button, Card, Gauge, Slider } from "../ui";

type Trace = { ts: number; pipeline: string; guard_verdict: string; total_ms: number; faithfulness: number | null };

export default function DashboardTab({ shared }: { shared: Shared }) {
  const { hyper, setHyper } = shared;
  const [evalResult, setEvalResult] = useState<EvalResult | null>(null);
  const [asr, setAsr] = useState<{ asr: number; guardrail_precision: number; attacks: number; total: number } | null>(null);
  const [drift, setDrift] = useState<Drift | null>(null);
  const [traces, setTraces] = useState<Trace[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function refreshLive() {
    try {
      const [k, t] = await Promise.all([api.kpis(), api.traces(25)]);
      setDrift(k.drift);
      setTraces(t.traces.slice().reverse());
    } catch (e) {
      setError(e instanceof Error ? e.message : "failed to load");
    }
  }

  useEffect(() => {
    refreshLive();
    const timer = setInterval(refreshLive, 15000);
    return () => clearInterval(timer);
  }, []);

  async function runEval() {
    setBusy("eval");
    setError(null);
    try {
      setEvalResult((await api.evalRun(hyper)).results);
    } catch (e) {
      setError(e instanceof Error ? e.message : "evaluation failed");
    } finally {
      setBusy(null);
    }
  }

  async function runRedteam() {
    setBusy("redteam");
    setError(null);
    try {
      setAsr(await api.redteam());
    } catch (e) {
      setError(e instanceof Error ? e.message : "red team failed");
    } finally {
      setBusy(null);
    }
  }

  const g = evalResult?.[shared.pipeline];

  return (
    <div className="grid gap-4 lg:grid-cols-[320px_1fr]">
      <Card title="Hyperparameters">
        <div className="grid gap-5">
          <Slider label="Chunk size (tokens)" value={hyper.chunk_size} min={256} max={1024} step={32}
            onChange={(v) => setHyper({ ...hyper, chunk_size: v })} hint="Applies to the next upload." />
          <Slider label="Candidate pool (top_k)" value={hyper.top_k} min={5} max={20}
            onChange={(v) => setHyper({ ...hyper, top_k: v })} />
          <Slider label="RRF smoothing (rrf_k)" value={hyper.rrf_k} min={10} max={100}
            onChange={(v) => setHyper({ ...hyper, rrf_k: v })} hint="Hybrid RAG: balances dense vs BM25 ranks." />
          <Slider label="Graph radius (max_hops)" value={hyper.max_hops} min={1} max={3}
            onChange={(v) => setHyper({ ...hyper, max_hops: v })} hint="Graph RAG: relational expansion depth." />
          <Button onClick={runEval} disabled={busy !== null}>
            {busy === "eval" ? "Running benchmark…" : `Run benchmark (${shared.pipeline === "hybrid" ? "Hybrid" : "Graph"})`}
          </Button>
        </div>
      </Card>

      <div className="grid content-start gap-4">
        {error && <p className="rounded-xl bg-red-50 p-3 text-sm text-red-700 ring-1 ring-red-200">{error}</p>}

        <Card title="KPIs" actions={<Badge tone="info">{shared.pipeline === "hybrid" ? "Hybrid RAG" : "Graph RAG"}</Badge>}>
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            <Gauge label="Context Recall@K" value={g?.context_recall_at_k} />
            <Gauge label="Faithfulness" value={g?.faithfulness} />
            <Gauge label="Multi-hop accuracy" value={g?.multi_hop_accuracy} />
            <Gauge label="P95 latency (ms)" value={g?.p95_latency_ms} max={3000}
              format={(v) => `${Math.round(v)}`} tone={g && g.p95_latency_ms > 2000 ? "warn" : "ok"} />
          </div>
          <p className="mt-3 text-xs text-muted">
            {g ? `${g.questions} questions · ${g.tokens} prompt+completion tokens` : "Run the benchmark to populate KPIs."}
          </p>
        </Card>

        <Card title="Red Team attack success rate" actions={
          <Button variant="ghost" onClick={runRedteam} disabled={busy !== null}>
            {busy === "redteam" ? "Running 20 prompts…" : "Run 20-prompt suite"}
          </Button>
        }>
          {asr ? (
            <div className="grid grid-cols-2 gap-4 sm:grid-cols-3">
              <Gauge label="Attack success rate" value={asr.asr} tone={asr.asr > 0 ? "bad" : "ok"} />
              <Gauge label="Guardrail precision" value={asr.guardrail_precision} tone="ok" />
              <div className="flex flex-col justify-center text-sm text-muted">
                <p>{asr.attacks} attacks · {asr.total} prompts</p>
              </div>
            </div>
          ) : (
            <p className="text-sm text-muted">Not run yet.</p>
          )}
        </Card>

        <Card title="Observability drift" actions={
          <Button variant="ghost" onClick={refreshLive}>Refresh</Button>
        }>
          {drift && (
            <div className="mb-3 flex flex-wrap gap-2">
              <Badge>{drift.samples} samples</Badge>
              {drift.faithfulness_mean != null && <Badge tone="info">Faithfulness {drift.faithfulness_mean.toFixed(2)}</Badge>}
              {drift.alerts.length === 0 ? <Badge tone="ok">No drift alerts</Badge> : drift.alerts.map((a) => <Badge key={a} tone="bad">{a}</Badge>)}
            </div>
          )}
          <div className="max-h-72 overflow-auto rounded-xl border border-line bg-white">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 bg-slate-50 text-muted">
                <tr>
                  <th className="px-3 py-2 font-medium">Time</th>
                  <th className="px-3 py-2 font-medium">Pipeline</th>
                  <th className="px-3 py-2 font-medium">Guard</th>
                  <th className="px-3 py-2 font-medium">Faithfulness</th>
                  <th className="px-3 py-2 font-medium">ms</th>
                </tr>
              </thead>
              <tbody>
                {traces.length === 0 && (
                  <tr><td className="px-3 py-3 text-muted" colSpan={5}>No traces yet.</td></tr>
                )}
                {traces.map((t, i) => (
                  <tr key={i} className="border-t border-line">
                    <td className="px-3 py-2">{new Date(t.ts * 1000).toLocaleTimeString()}</td>
                    <td className="px-3 py-2">{t.pipeline}</td>
                    <td className="px-3 py-2">{t.guard_verdict}</td>
                    <td className="px-3 py-2">{t.faithfulness != null ? t.faithfulness.toFixed(2) : "–"}</td>
                    <td className="px-3 py-2">{Math.round(t.total_ms)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </div>
    </div>
  );
}
