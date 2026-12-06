'use client';

import { useEffect, useState, useRef, useCallback, useMemo } from 'react';
import ForceGraph2D, { type ForceGraphMethods, type NodeObject } from 'react-force-graph-2d';
import type { GraphData, GraphNode } from '@/types';

interface ApiGraphResponse {
  nodes: Array<{ id: string | number; name?: string; val?: number; [key: string]: unknown }>;
  edges: Array<{ source: string | number; target: string | number; name?: string }>;
}

interface ThemePalette {
  canvasBg: string;
  hubColor: string;
  conceptColor: string;
  highlightColor: string;
  linkColor: string;
  textColor: string;
}

function readThemePalette(): ThemePalette {
  if (typeof window === 'undefined') {
    return {
      canvasBg: '#faf7f5',
      hubColor: '#8c3b4a',
      conceptColor: '#5b3e96',
      highlightColor: '#2e6b3e',
      linkColor: 'rgba(39, 39, 42, 0.22)',
      textColor: '#18181b',
    };
  }
  const styles = getComputedStyle(document.documentElement);
  const theme = document.documentElement.getAttribute('data-theme');
  return {
    canvasBg: theme === 'transit' ? '#fbf9e8' : '#faf7f5',
    hubColor: styles.getPropertyValue('--accent-primary').trim() || '#8c3b4a',
    conceptColor: styles.getPropertyValue('--accent-secondary').trim() || '#5b3e96',
    highlightColor: styles.getPropertyValue('--accent-tertiary').trim() || '#ea580c',
    linkColor: 'rgba(39, 39, 42, 0.22)',
    textColor: styles.getPropertyValue('--ink-primary').trim() || '#18181b',
  };
}

const GraphExplorer = () => {
  const [graphData, setGraphData] = useState<GraphData>({ nodes: [], links: [] });
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string>('');
  const [searchTerm, setSearchTerm] = useState<string>('');
  const [selectedNode, setSelectedNode] = useState<GraphNode | null>(null);
  const [palette, setPalette] = useState<ThemePalette>(readThemePalette);

  const fgRef = useRef<ForceGraphMethods<NodeObject<GraphNode>> | undefined>(undefined);

  // React to dual-theme changes (Blush Editorial <-> Transit Signal)
  useEffect(() => {
    setPalette(readThemePalette());
    const observer = new MutationObserver(() => {
      setPalette(readThemePalette());
    });
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['data-theme'],
    });
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const fetchGraph = async () => {
      try {
        const API_BASE_URL =
          process.env.NEXT_PUBLIC_API_BASE_URL || 'http://localhost:8000';
        const res = await fetch(`${API_BASE_URL}/api/v1/graph`);
        if (!res.ok) throw new Error('Failed to fetch graph data');
        const data: ApiGraphResponse = await res.json();

        const processedNodes: GraphNode[] = data.nodes.map((n) => ({
          ...n,
          id: String(n.id),
        }));
        const processedLinks = data.edges.map((e) => ({
          source: String(e.source),
          target: String(e.target),
          name: e.name,
        }));

        setGraphData({ nodes: processedNodes, links: processedLinks });
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Unknown error');
      } finally {
        setLoading(false);
      }
    };
    void fetchGraph();
  }, []);

  // Spread out force layout so nodes never clump into overlapping blobs
  useEffect(() => {
    if (!fgRef.current) return;
    const fg = fgRef.current as unknown as {
      d3Force: (name: string) => { strength?: (v: number) => void; distance?: (v: number) => void } | undefined;
    };
    const charge = fg.d3Force('charge');
    if (charge?.strength) charge.strength(-180);
    const link = fg.d3Force('link');
    if (link?.distance) link.distance(65);
  }, [graphData]);

  const handleNodeClick = useCallback((node: NodeObject<GraphNode>) => {
    setSelectedNode(node);
    if (fgRef.current && node.x !== undefined && node.y !== undefined) {
      fgRef.current.centerAt(node.x, node.y, 600);
      fgRef.current.zoom(2.6, 700);
    }
  }, []);

  const handleZoom = (factor: number) => {
    if (!fgRef.current) return;
    const current = fgRef.current.zoom();
    if (typeof current === 'number') {
      fgRef.current.zoom(current * factor, 300);
    }
  };

  const neighbors = useMemo(() => {
    if (!selectedNode) return [];
    const connected = new Set<string>();
    for (const link of graphData.links) {
      const s = typeof link.source === 'object' ? (link.source as GraphNode).id : String(link.source);
      const t = typeof link.target === 'object' ? (link.target as GraphNode).id : String(link.target);
      if (s === selectedNode.id) connected.add(t);
      if (t === selectedNode.id) connected.add(s);
    }
    return Array.from(connected);
  }, [selectedNode, graphData.links]);

  const docCount = useMemo(
    () => graphData.nodes.filter((n) => String(n.id).includes('.')).length,
    [graphData.nodes]
  );

  if (loading) {
    return (
      <div className="editorial-card flex justify-center items-center h-[580px]">
        <div className="animate-pulse font-mono-tech text-xs uppercase tracking-widest text-[var(--ink-secondary)]">
          Loading Knowledge Graph...
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="editorial-card flex justify-center items-center h-[580px] text-[var(--accent-tertiary)] text-sm font-medium">
        Error loading graph: {error}
      </div>
    );
  }

  if (graphData.nodes.length === 0) {
    return (
      <div className="editorial-card flex flex-col justify-center items-center h-[420px] text-center p-6">
        <p className="font-serif-editorial italic text-2xl text-[var(--ink-primary)] mb-1">
          No concepts mapped yet
        </p>
        <p className="text-xs font-mono-tech text-[var(--ink-muted)]">
          Upload private documents in 01 Knowledge Hub to build your offline Knowledge Graph.
        </p>
      </div>
    );
  }

  return (
    <div className="editorial-card overflow-hidden">
      {/* Top Window Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 border-b border-[var(--border-subtle)] bg-[#FDFCFB]">
        <div className="flex items-center gap-2">
          <div className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-[#D6D0CC]" />
            <span className="w-2.5 h-2.5 rounded-full bg-[#D6D0CC]" />
            <span className="w-2.5 h-2.5 rounded-full bg-[#D6D0CC]" />
          </div>
          <span className="text-xs font-semibold text-[var(--ink-primary)]">
            Knowledge Graph Explorer
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => handleZoom(1.4)}
            className="editorial-pill px-2.5 py-1 rounded-full text-[11px] font-bold cursor-pointer"
            title="Zoom In"
          >
            +
          </button>
          <button
            type="button"
            onClick={() => handleZoom(0.7)}
            className="editorial-pill px-2.5 py-1 rounded-full text-[11px] font-bold cursor-pointer"
            title="Zoom Out"
          >
            −
          </button>
          <button
            type="button"
            onClick={() => fgRef.current?.zoomToFit(400, 50)}
            className="editorial-pill px-2.5 py-1 rounded-full text-[11px] font-semibold cursor-pointer"
          >
            Zoom to Fit
          </button>
          {selectedNode && (
            <button
              type="button"
              onClick={() => setSelectedNode(null)}
              className="editorial-pill px-2.5 py-1 rounded-full text-[11px] font-semibold cursor-pointer"
            >
              Clear
            </button>
          )}
        </div>
      </div>

      {/* Main Split: Graph Canvas + Right Inspector Panel (SurrealDB Style) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 h-[640px]">
        <div className="lg:col-span-9 h-[400px] lg:h-full relative" style={{ backgroundColor: palette.canvasBg }}>
          <ForceGraph2D
            ref={fgRef}
            graphData={graphData}
            nodeLabel="name"
            nodeRelSize={3}
            nodeVal={(node) => Math.min(3.5, Math.max(0.8, Number((node as GraphNode).val || 1) * 0.35))}
            nodeCanvasObject={(node, ctx, globalScale) => {
              const gNode = node as NodeObject<GraphNode>;
              const id = String(gNode.id);
              const isDoc = id.includes('.');
              const isMatch = Boolean(searchTerm && id.toLowerCase().includes(searchTerm.toLowerCase()));
              const isSelected = selectedNode?.id === id;
              const radius = isDoc ? 6 : 3.5;
              const color = isMatch || isSelected
                ? palette.highlightColor
                : isDoc
                ? palette.hubColor
                : palette.conceptColor;

              ctx.beginPath();
              ctx.arc(gNode.x ?? 0, gNode.y ?? 0, radius, 0, 2 * Math.PI, false);
              ctx.fillStyle = color;
              ctx.fill();
              ctx.lineWidth = isSelected ? 1.5 / globalScale : 0.8 / globalScale;
              ctx.strokeStyle = '#ffffff';
              ctx.stroke();

              if (isDoc || isSelected || isMatch || globalScale >= 1.6) {
                const label = String(gNode.name || id);
                const fontSize = Math.max(3.5, 10 / globalScale);
                ctx.font = `${isDoc ? '600' : '400'} ${fontSize}px sans-serif`;
                ctx.textAlign = 'center';
                ctx.textBaseline = 'top';
                ctx.fillStyle = palette.textColor;
                ctx.fillText(label.slice(0, 28), gNode.x ?? 0, (gNode.y ?? 0) + radius + 2);
              }
            }}
            linkColor={() => palette.linkColor}
            linkWidth={0.9}
            linkDirectionalArrowLength={3}
            linkDirectionalArrowRelPos={1}
            onNodeClick={handleNodeClick}
            backgroundColor={palette.canvasBg}
          />
        </div>

        {/* Right Inspector Sidebar */}
        <aside className="lg:col-span-3 border-t lg:border-t-0 lg:border-l border-[var(--border-subtle)] bg-[var(--surface-paper)] p-4 flex flex-col gap-4 overflow-y-auto">
          <div>
            <div className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)] mb-2">
              Filter Nodes
            </div>
            <input
              type="text"
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              placeholder="Search concept or file..."
              className="editorial-input w-full px-3 py-1.5 rounded-lg text-xs"
            />
          </div>

          <div className="grid grid-cols-3 gap-2 text-center">
            <div className="p-2 rounded-lg bg-[var(--surface-muted)]/50 border border-[var(--border-subtle)]">
              <div className="font-mono-tech text-[10px] text-[var(--ink-muted)]">Nodes</div>
              <div className="font-mono-tech text-sm font-bold text-[var(--ink-primary)]">
                {graphData.nodes.length}
              </div>
            </div>
            <div className="p-2 rounded-lg bg-[var(--surface-muted)]/50 border border-[var(--border-subtle)]">
              <div className="font-mono-tech text-[10px] text-[var(--ink-muted)]">Edges</div>
              <div className="font-mono-tech text-sm font-bold text-[var(--ink-primary)]">
                {graphData.links.length}
              </div>
            </div>
            <div className="p-2 rounded-lg bg-[var(--surface-muted)]/50 border border-[var(--border-subtle)]">
              <div className="font-mono-tech text-[10px] text-[var(--ink-muted)]">Docs</div>
              <div className="font-mono-tech text-sm font-bold text-[var(--accent-secondary)]">
                {docCount}
              </div>
            </div>
          </div>

          <div className="space-y-1.5 text-xs">
            <div className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
              Legend
            </div>
            <div className="flex items-center gap-2">
              <span className="w-3 h-3 rounded-full border border-[var(--border-ink)]/30" style={{ backgroundColor: palette.hubColor }} />
              <span className="text-[var(--ink-secondary)]">Document Hub</span>
            </div>
            <div className="flex items-center gap-2">
              <span className="w-3 h-3 rounded-full border border-[var(--border-ink)]/30" style={{ backgroundColor: palette.conceptColor }} />
              <span className="text-[var(--ink-secondary)]">Extracted Concept</span>
            </div>
            <div className="flex items-center gap-2">
              <span className="w-3 h-3 rounded-full border border-[var(--border-ink)]/30" style={{ backgroundColor: palette.highlightColor }} />
              <span className="text-[var(--ink-secondary)]">Selected / Matched</span>
            </div>
          </div>

          <div className="pt-3 border-t border-[var(--border-subtle)] flex-1">
            <div className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-muted)] mb-2">
              Node Inspector
            </div>
            {selectedNode ? (
              <div className="space-y-2.5 text-xs">
                <div className="p-2.5 rounded-lg bg-[var(--surface-muted)]/50 border border-[var(--border-subtle)]">
                  <div className="font-bold text-[var(--ink-primary)] break-all">
                    {selectedNode.name || selectedNode.id}
                  </div>
                  <div className="font-mono-tech text-[10px] text-[var(--accent-secondary)] mt-0.5">
                    {String(selectedNode.id).includes('.') ? 'Document Hub' : 'Concept Entity'}
                  </div>
                </div>

                <div>
                  <div className="font-mono-tech text-[10px] text-[var(--ink-muted)] mb-1">
                    Connected ({neighbors.length})
                  </div>
                  <div className="flex flex-wrap gap-1">
                    {neighbors.slice(0, 12).map((nb) => (
                      <span
                        key={nb}
                        className="font-mono-tech text-[10px] px-2 py-0.5 rounded-full bg-[var(--surface-muted)] border border-[var(--border-subtle)] text-[var(--ink-secondary)]"
                      >
                        {nb}
                      </span>
                    ))}
                  </div>
                </div>
              </div>
            ) : (
              <p className="text-[11px] text-[var(--ink-muted)]">
                Click any node in the graph to inspect its type and connected concepts.
              </p>
            )}
          </div>
        </aside>
      </div>
    </div>
  );
};

export default GraphExplorer;
