import { useEffect, useMemo, useState } from "react";
import { Background, Controls, MarkerType, ReactFlow, type Edge, type Node } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { api, type Workflow } from "../api";
import type { Shared } from "../App";
import { Badge, Card } from "../ui";

// Positions for a left-to-right DAG; coordinates are fixed so the layout stays readable on any width.
const POS: Record<string, { x: number; y: number }> = {
  red_team_guard: { x: 0, y: 120 },
  safe_refusal: { x: 240, y: 0 },
  router: { x: 240, y: 240 },
  hybrid_search: { x: 480, y: 120 },
  graph_traversal: { x: 480, y: 300 },
  rrf_reranker: { x: 720, y: 210 },
  grounded_synthesizer: { x: 960, y: 210 },
  observability: { x: 1200, y: 210 },
};
// Nodes the user may toggle. START/END are structural.
const TOGGLEABLE = new Set(Object.keys(POS));

export default function WorkflowTab({ shared }: { shared: Shared }) {
  const [wf, setWf] = useState<Workflow | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.workflow().then(setWf).catch((e) => setError(e.message));
  }, []);

  const enabled = (id: string) => shared.nodeFlags[id] !== false;

  const nodes: Node[] = useMemo(() => {
    if (!wf) return [];
    return wf.nodes.map((id) => ({
      id,
      position: POS[id] ?? { x: 0, y: 0 },
      data: { label: id.replace(/_/g, " ") },
      className: enabled(id)
        ? "!bg-white !border-indigo-300 !text-ink !rounded-xl !shadow-sm !text-xs !font-medium !w-44"
        : "!bg-slate-100 !border-dashed !border-slate-300 !text-slate-400 !rounded-xl !text-xs !w-44 line-through",
    }));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [wf, shared.nodeFlags]);

  const edges: Edge[] = useMemo(() => {
    if (!wf) return [];
    return wf.edges.map(([source, target, label], i) => {
      const bypassed = !enabled(target) && TOGGLEABLE.has(target);
      return {
        id: `e${i}`,
        source,
        target,
        label: label ?? undefined,
        animated: !bypassed && source !== "START",
        style: { stroke: bypassed ? "#cbd5e1" : "#4f46e5", strokeDasharray: bypassed ? "4 4" : undefined },
        markerEnd: { type: MarkerType.ArrowClosed, color: bypassed ? "#cbd5e1" : "#4f46e5" },
        labelStyle: { fontSize: 11, fill: "#64748b" },
      };
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [wf, shared.nodeFlags]);

  function onNodeClick(_: unknown, node: Node) {
    if (!TOGGLEABLE.has(node.id)) return;
    shared.setNodeFlags({ ...shared.nodeFlags, [node.id]: !enabled(node.id) });
  }

  return (
    <div className="grid gap-4">
      <Card
        title="LangGraph StateGraph"
        actions={
          <div className="flex flex-wrap gap-2">
            <Badge tone="info">Shared by Hybrid and Graph RAG</Badge>
            <Badge>Tap a stage to enable or bypass it</Badge>
          </div>
        }
      >
        <div className="h-[360px] w-full overflow-hidden rounded-xl border border-line bg-white sm:h-[440px]">
          {error && <p className="p-4 text-sm text-red-600">Workflow unavailable: {error}</p>}
          {wf && (
            <ReactFlow
              nodes={nodes}
              edges={edges}
              onNodeClick={onNodeClick}
              fitView
              fitViewOptions={{ padding: 0.2 }}
              nodesDraggable={false}
              nodesConnectable={false}
              proOptions={{ hideAttribution: true }}
            >
              <Background gap={18} color="#e2e8f0" />
              <Controls showInteractive={false} />
            </ReactFlow>
          )}
        </div>
        <p className="mt-2 text-xs text-muted">
          Bypassing a stage is recorded in every trace. The red-team guard can be bypassed only for testing, and
          the trace shows it.
        </p>
      </Card>
      <Card title="Stage toggles">
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          {[...TOGGLEABLE].map((id) => (
            <label key={id} className="flex min-h-11 cursor-pointer items-center gap-2 rounded-xl px-2 text-sm ring-1 ring-line">
              <input
                type="checkbox"
                className="h-4 w-4 accent-indigo-600"
                checked={enabled(id)}
                onChange={() => shared.setNodeFlags({ ...shared.nodeFlags, [id]: !enabled(id) })}
              />
              <span className="truncate">{id.replace(/_/g, " ")}</span>
            </label>
          ))}
        </div>
      </Card>
    </div>
  );
}
