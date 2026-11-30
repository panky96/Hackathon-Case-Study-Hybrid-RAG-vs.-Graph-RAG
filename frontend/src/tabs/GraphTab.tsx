import { useEffect, useMemo, useRef, useState } from "react";
import ForceGraph3D from "react-force-graph-3d";
import { api, type GraphView } from "../api";
import type { Shared } from "../App";
import { Badge, Button, Card } from "../ui";

/** Place nodes evenly on a sphere (Fibonacci lattice) so the layout reads as a spherical graph. */
function spherePositions(n: number, radius: number) {
  const golden = Math.PI * (3 - Math.sqrt(5));
  return Array.from({ length: n }, (_, i) => {
    const y = n === 1 ? 0 : 1 - (i / (n - 1)) * 2;
    const r = Math.sqrt(1 - y * y);
    const theta = golden * i;
    return { x: radius * r * Math.cos(theta), y: radius * y, z: radius * r * Math.sin(theta) };
  });
}

export default function GraphTab({ shared }: { shared: Shared }) {
  const [graph, setGraph] = useState<GraphView | null>(null);
  const [error, setError] = useState<string | null>(null);
  const boxRef = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ w: 600, h: 420 });

  useEffect(() => {
    api.graph().then(setGraph).catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    const el = boxRef.current;
    if (!el) return;
    const ro = new ResizeObserver(([entry]) =>
      setSize({ w: Math.floor(entry.contentRect.width), h: Math.max(300, Math.floor(entry.contentRect.width * 0.7)) }),
    );
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const data = useMemo(() => {
    if (!graph) return { nodes: [], links: [] };
    const pos = spherePositions(graph.nodes.length, 120);
    const nodes = graph.nodes.map((n, i) => ({ ...n, fx: pos[i].x, fy: pos[i].y, fz: pos[i].z }));
    const links = graph.edges.map((e) => ({ ...e, source: e.source, target: e.target }));
    return { nodes, links };
  }, [graph]);

  const nodeSelected = (id: string) => shared.nodeFilter === null || shared.nodeFilter.includes(id);
  const edgeSelected = (id: string) => shared.edgeFilter === null || shared.edgeFilter.includes(id);

  function toggleNode(id: string) {
    const all = graph?.nodes.map((n) => n.id) ?? [];
    const current = shared.nodeFilter ?? all;
    shared.setNodeFilter(current.includes(id) ? current.filter((x) => x !== id) : [...current, id]);
  }

  function toggleEdge(id: string) {
    const all = graph?.edges.map((e) => e.id) ?? [];
    const current = shared.edgeFilter ?? all;
    shared.setEdgeFilter(current.includes(id) ? current.filter((x) => x !== id) : [...current, id]);
  }

  const activeNodes = graph ? graph.nodes.filter((n) => nodeSelected(n.id)).length : 0;

  return (
    <div className="grid gap-4 lg:grid-cols-[1fr_340px]">
      <Card
        title="3D spherical knowledge graph"
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <Badge tone="info">{activeNodes} / {graph?.nodes.length ?? 0} nodes in context</Badge>
            <Button variant="ghost" onClick={() => { shared.setNodeFilter(null); shared.setEdgeFilter(null); }}>
              Reset selection
            </Button>
          </div>
        }
      >
        <div ref={boxRef} className="h-[300px] w-full overflow-hidden rounded-xl bg-gradient-to-b from-white to-indigo-50/50 sm:h-[420px]">
          {error && <p className="p-4 text-sm text-red-600">Graph unavailable: {error}</p>}
          {!error && graph && graph.nodes.length === 0 && (
            <p className="p-4 text-sm text-muted">No entities yet. Upload documents in Ingest &amp; Chat to build the graph.</p>
          )}
          {graph && graph.nodes.length > 0 && (
            <ForceGraph3D
              width={size.w}
              height={size.h}
              graphData={data}
              backgroundColor="rgba(0,0,0,0)"
              nodeLabel={(n: any) => `${n.label} · community ${n.community}`}
              nodeColor={(n: any) => (nodeSelected(n.id) ? "#4f46e5" : "#cbd5e1")}
              linkColor={(l: any) => (edgeSelected(l.id) ? "#06b6d4" : "#e2e8f0")}
              linkLabel={(l: any) => l.relation}
              linkWidth={1}
              onNodeClick={(n: any) => toggleNode(n.id)}
              onLinkClick={(l: any) => toggleEdge(l.id)}
              enableNodeDrag={false}
              controlType="orbit"
            />
          )}
        </div>
        <p className="mt-2 text-xs text-muted">Tap a node or edge to include or exclude it from retrieval. Excluded items are not used for Graph RAG answers.</p>
      </Card>

      <div className="grid content-start gap-4">
        <Card title="Nodes (entities)">
          <ul className="grid max-h-64 gap-1 overflow-y-auto pr-1">
            {graph?.nodes.map((n) => (
              <li key={n.id}>
                <label className="flex min-h-11 cursor-pointer items-center justify-between gap-2 rounded-lg px-2 text-sm hover:bg-slate-50">
                  <span className="flex items-center gap-2">
                    <input type="checkbox" className="h-4 w-4 accent-indigo-600" checked={nodeSelected(n.id)} onChange={() => toggleNode(n.id)} />
                    {n.label}
                  </span>
                  <span className="text-xs text-muted">{n.chunks} chunks</span>
                </label>
              </li>
            ))}
          </ul>
        </Card>
        <Card title="Edges (typed relations)">
          <ul className="grid max-h-64 gap-1 overflow-y-auto pr-1">
            {graph?.edges.map((e) => (
              <li key={e.id}>
                <label className="flex min-h-11 cursor-pointer items-center gap-2 rounded-lg px-2 text-xs hover:bg-slate-50">
                  <input type="checkbox" className="h-4 w-4 accent-cyan-600" checked={edgeSelected(e.id)} onChange={() => toggleEdge(e.id)} />
                  <span className="truncate">{e.source.replace("ent:", "")} → {e.relation} → {e.target.replace("ent:", "")}</span>
                </label>
              </li>
            ))}
          </ul>
        </Card>
      </div>
    </div>
  );
}
