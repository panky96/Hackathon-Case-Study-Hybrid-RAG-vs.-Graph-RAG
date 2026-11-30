import { useState } from "react";
import { Database, GitBranch, LayoutDashboard, MessageSquare, Network, Scale } from "lucide-react";
import { type Area, type Hyper, type Pipeline } from "./api";
import ChatTab from "./tabs/ChatTab";
import GraphTab from "./tabs/GraphTab";
import WorkflowTab from "./tabs/WorkflowTab";
import DashboardTab from "./tabs/DashboardTab";
import CompareTab from "./tabs/CompareTab";
import { cx } from "./ui";

export type Shared = {
  area: Area;
  setArea: (a: Area) => void;
  pipeline: Pipeline;
  setPipeline: (p: Pipeline) => void;
  hyper: Hyper;
  setHyper: (h: Hyper) => void;
  nodeFlags: Record<string, boolean>;
  setNodeFlags: (f: Record<string, boolean>) => void;
  nodeFilter: string[] | null;
  setNodeFilter: (n: string[] | null) => void;
  edgeFilter: string[] | null;
  setEdgeFilter: (e: string[] | null) => void;
};

const TABS = [
  { key: "chat", label: "Ingest & Chat", icon: MessageSquare },
  { key: "graph", label: "Knowledge Graph", icon: Network },
  { key: "workflow", label: "LangGraph Flow", icon: GitBranch },
  { key: "dashboard", label: "Tuning & KPIs", icon: LayoutDashboard },
  { key: "compare", label: "Live Comparison", icon: Scale },
] as const;
type TabKey = (typeof TABS)[number]["key"];

const DEFAULT_HYPER: Hyper = { chunk_size: 512, top_k: 10, rrf_k: 60, max_hops: 2 };

export default function App() {
  const [tab, setTab] = useState<TabKey>("chat");
  const [shared, setShared] = useState<Shared>({
    area: "grc",
    setArea: (area) => setShared((s) => ({ ...s, area })),
    pipeline: "hybrid",
    setPipeline: (pipeline) => setShared((s) => ({ ...s, pipeline })),
    hyper: DEFAULT_HYPER,
    setHyper: (hyper) => setShared((s) => ({ ...s, hyper })),
    nodeFlags: {},
    setNodeFlags: (nodeFlags) => setShared((s) => ({ ...s, nodeFlags })),
    nodeFilter: null,
    setNodeFilter: (nodeFilter) => setShared((s) => ({ ...s, nodeFilter })),
    edgeFilter: null,
    setEdgeFilter: (edgeFilter) => setShared((s) => ({ ...s, edgeFilter })),
  });

  return (
    <div className="flex min-h-full flex-col">
      <header className="sticky top-0 z-20 border-b border-line bg-white/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-3 px-4 py-3">
          <div className="flex items-center gap-2">
            <span className="brand-gradient grid h-9 w-9 place-items-center rounded-xl text-white">
              <Database className="h-5 w-5" aria-hidden />
            </span>
            <div className="leading-tight">
              <p className="text-sm font-semibold">RAG Benchmark</p>
              <p className="text-xs text-muted">Hybrid vs Graph · Enterprise AI</p>
            </div>
          </div>
          <nav className="hidden gap-1 md:flex" aria-label="Primary">
            {TABS.map(({ key, label, icon: Icon }) => (
              <button
                key={key}
                onClick={() => setTab(key)}
                className={cx(
                  "flex items-center gap-2 rounded-xl px-3 py-2 text-sm font-medium transition",
                  tab === key ? "bg-indigo-50 text-accent" : "text-muted hover:bg-slate-100",
                )}
              >
                <Icon className="h-4 w-4" aria-hidden />
                {label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="mx-auto w-full max-w-7xl flex-1 px-3 pb-24 pt-4 sm:px-5 md:pb-8">
        {tab === "chat" && <ChatTab shared={shared} />}
        {tab === "graph" && <GraphTab shared={shared} />}
        {tab === "workflow" && <WorkflowTab shared={shared} />}
        {tab === "dashboard" && <DashboardTab shared={shared} />}
        {tab === "compare" && <CompareTab shared={shared} />}
      </main>

      {/* Phone navigation: fixed bottom bar, scrolls horizontally on very small screens. */}
      <nav className="fixed inset-x-0 bottom-0 z-20 flex overflow-x-auto border-t border-line bg-white/95 px-1 py-1 backdrop-blur md:hidden" aria-label="Mobile">
        {TABS.map(({ key, label, icon: Icon }) => (
          <button
            key={key}
            onClick={() => setTab(key)}
            className={cx(
              "flex min-h-12 min-w-[4.5rem] flex-1 flex-col items-center justify-center gap-0.5 rounded-lg px-1 text-[11px] font-medium",
              tab === key ? "text-accent" : "text-muted",
            )}
          >
            <Icon className="h-5 w-5" aria-hidden />
            {label}
          </button>
        ))}
      </nav>
    </div>
  );
}
