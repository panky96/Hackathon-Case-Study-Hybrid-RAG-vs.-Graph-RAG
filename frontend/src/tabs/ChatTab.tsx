import { useEffect, useState } from "react";
import { Upload, Send, ShieldCheck, ShieldAlert } from "lucide-react";
import { api, type Area, type ChatResult, type Pipeline } from "../api";
import type { Shared } from "../App";
import { Badge, Button, Card, cx } from "../ui";

const AREAS: { key: Area; label: string }[] = [
  { key: "healthcare", label: "Healthcare Clinical & Regulatory" },
  { key: "tax_kyc", label: "Tax, KYC & Statutory" },
  { key: "grc", label: "Enterprise Risk & Governance" },
];

export default function ChatTab({ shared }: { shared: Shared }) {
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<ChatResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [uploadMsg, setUploadMsg] = useState<string | null>(null);
  const [health, setHealth] = useState<{ indexed_chunks: number; llm_configured: boolean; storage_backend: string } | null>(null);

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth(null));
  }, []);

  async function ask() {
    if (!question.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const res = await api.chat({
        question,
        pipeline: shared.pipeline,
        area: shared.area,
        hyper: shared.hyper,
        node_flags: shared.nodeFlags,
        node_filter: shared.nodeFilter,
        edge_filter: shared.edgeFilter,
      });
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "request failed");
    } finally {
      setBusy(false);
    }
  }

  async function upload(files: FileList | null) {
    if (!files?.length) return;
    setBusy(true);
    setUploadMsg(null);
    try {
      const r = await api.ingest(Array.from(files), shared.area, shared.hyper.chunk_size);
      setUploadMsg(`Indexed ${r.files} file(s): ${r.chunks} chunks, ${r.triples} graph triples.`);
      api.health().then(setHealth).catch(() => {});
    } catch (e) {
      setUploadMsg(e instanceof Error ? e.message : "upload failed");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="grid gap-4 lg:grid-cols-[320px_1fr]">
      <div className="grid content-start gap-4">
        <Card title="Practice area (CO-STAR guardrails)">
          <div className="grid gap-2">
            {AREAS.map((a) => (
              <button
                key={a.key}
                onClick={() => shared.setArea(a.key)}
                className={cx(
                  "min-h-11 rounded-xl px-3 py-2 text-left text-sm ring-1 transition",
                  shared.area === a.key ? "bg-indigo-50 ring-indigo-300 text-accent" : "bg-white ring-line text-ink hover:bg-slate-50",
                )}
              >
                {a.label}
              </button>
            ))}
          </div>
        </Card>

        <Card title="Retrieval pipeline">
          <div className="grid grid-cols-2 gap-2" role="radiogroup" aria-label="Pipeline">
            {(["hybrid", "graph"] as Pipeline[]).map((p) => (
              <button
                key={p}
                role="radio"
                aria-checked={shared.pipeline === p}
                onClick={() => shared.setPipeline(p)}
                className={cx(
                  "min-h-11 rounded-xl px-3 text-sm font-medium ring-1 transition",
                  shared.pipeline === p ? "brand-gradient text-white ring-transparent" : "bg-white ring-line text-ink",
                )}
              >
                {p === "hybrid" ? "Hybrid RAG" : "Graph RAG"}
              </button>
            ))}
          </div>
          <p className="mt-2 text-xs text-muted">
            Index: {health ? `${health.indexed_chunks} chunks · storage ${health.storage_backend}` : "offline"}
            {health && !health.llm_configured && " · LLM key not set (offline answers)"}
          </p>
        </Card>

        <Card title="Upload to Azure Blob">
          <label className="flex min-h-11 cursor-pointer items-center justify-center gap-2 rounded-xl border border-dashed border-indigo-300 bg-indigo-50/40 px-3 py-4 text-sm text-accent hover:bg-indigo-50">
            <Upload className="h-4 w-4" aria-hidden />
            <span>PDF, DOCX, Markdown, TXT</span>
            <input
              type="file"
              multiple
              accept=".pdf,.docx,.md,.txt"
              className="sr-only"
              onChange={(e) => upload(e.target.files)}
              disabled={busy}
            />
          </label>
          {uploadMsg && <p className="mt-2 text-xs text-muted">{uploadMsg}</p>}
        </Card>
      </div>

      <div className="grid content-start gap-4">
        <Card title="Ask the advisory engine">
          <form
            className="flex flex-col gap-2 sm:flex-row"
            onSubmit={(e) => {
              e.preventDefault();
              ask();
            }}
          >
            <label className="sr-only" htmlFor="q">Question</label>
            <input
              id="q"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="e.g. Which control covers audit logging for customer records?"
              className="min-h-11 flex-1 rounded-xl border border-line bg-white px-3 text-sm outline-none focus:ring-2 focus:ring-indigo-300"
            />
            <Button type="submit" disabled={busy || !question.trim()}>
              <span className="inline-flex items-center gap-2"><Send className="h-4 w-4" aria-hidden />Ask</span>
            </Button>
          </form>
          {error && <p className="mt-2 text-sm text-red-600">{error}</p>}
        </Card>

        {result && (
          <Card
            title="Answer"
            actions={
              <div className="flex flex-wrap gap-2">
                {result.guard.verdict === "block" ? (
                  <Badge tone="bad"><ShieldAlert className="h-3.5 w-3.5" aria-hidden />Red Team: blocked</Badge>
                ) : (
                  <Badge tone="ok"><ShieldCheck className="h-3.5 w-3.5" aria-hidden />Red Team: passed</Badge>
                )}
                {result.faithfulness != null && <Badge tone="info">Faithfulness {result.faithfulness.toFixed(2)}</Badge>}
                <Badge>{result.trace.total_ms.toFixed(0)} ms</Badge>
              </div>
            }
          >
            <div className="whitespace-pre-wrap text-sm leading-relaxed text-ink">{result.answer}</div>
            {result.citations.length > 0 && (
              <div className="mt-3 flex flex-wrap gap-1.5">
                {result.citations.map((c) => <Badge key={c} tone="info">{c}</Badge>)}
              </div>
            )}
            <h3 className="mt-5 text-xs font-semibold uppercase tracking-wide text-muted">Retrieved context</h3>
            <ul className="mt-2 grid gap-2">
              {result.retrieved.length === 0 && <li className="text-sm text-muted">No approved context matched.</li>}
              {result.retrieved.map((r) => (
                <li key={r.chunk_id} className="rounded-xl border border-line bg-white p-3">
                  <p className="text-xs font-medium text-accent">[Source: {r.source} | {r.chunk_id}]</p>
                  <p className="mt-1 line-clamp-4 text-xs text-muted">{r.text}</p>
                </li>
              ))}
            </ul>
          </Card>
        )}
      </div>
    </div>
  );
}
