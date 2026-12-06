'use client';

import { useEffect, useState, useRef, useCallback } from 'react';
import ForceGraph2D, { type ForceGraphMethods, type NodeObject } from 'react-force-graph-2d';
import type { GraphData, GraphNode } from '@/types';

interface ApiGraphResponse {
  nodes: Array<{ id: string | number; name?: string; [key: string]: unknown }>;
  edges: Array<{ source: string | number; target: string | number; name?: string }>;
}

const GraphExplorer = () => {
  const [graphData, setGraphData] = useState<GraphData>({ nodes: [], links: [] });
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string>('');
  const fgRef = useRef<ForceGraphMethods<NodeObject<GraphNode>> | undefined>(undefined);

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

  const handleNodeClick = useCallback((node: NodeObject<GraphNode>) => {
    if (fgRef.current && node.x !== undefined && node.y !== undefined) {
      fgRef.current.centerAt(node.x, node.y, 1000);
      fgRef.current.zoom(8, 2000);
    }
  }, []);

  if (loading) {
    return (
      <div className="editorial-card flex justify-center items-center h-[580px]">
        <div className="animate-pulse font-mono-tech text-xs uppercase tracking-widest text-[#52525B]">
          Loading Knowledge Graph...
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="editorial-card flex justify-center items-center h-[580px] text-[#8C3B4A] text-sm font-medium">
        Error loading graph: {error}
      </div>
    );
  }

  if (graphData.nodes.length === 0) {
    return (
      <div className="editorial-card flex flex-col justify-center items-center h-[420px] text-center p-6">
        <p className="font-serif-editorial italic text-2xl text-[#18181B] mb-1">
          No concepts mapped yet
        </p>
        <p className="text-xs font-mono-tech text-[#71717A]">
          Upload private documents in Knowledge Hub to build your offline concept graph.
        </p>
      </div>
    );
  }

  return (
    <div className="editorial-card overflow-hidden" style={{ height: '650px' }}>
      <div className="flex items-center justify-between px-4 py-2.5 border-b border-[#DED7D2] bg-[#FDFCFB]">
        <div className="flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-full bg-[#D6D0CC]" />
          <span className="w-2.5 h-2.5 rounded-full bg-[#D6D0CC]" />
          <span className="w-2.5 h-2.5 rounded-full bg-[#D6D0CC]" />
        </div>
        <span className="text-xs font-semibold text-[#18181B]">
          Knowledge Graph ({graphData.nodes.length} nodes · {graphData.links.length} edges)
        </span>
      </div>
      <div className="h-[calc(100%-41px)] bg-[#FAF7F5]">
        <ForceGraph2D
          ref={fgRef}
          graphData={graphData}
          nodeLabel="name"
          nodeColor={() => '#8C3B4A'}
          nodeRelSize={6}
          linkColor={() => 'rgba(39, 39, 42, 0.22)'}
          linkWidth={1.2}
          linkDirectionalArrowLength={3.5}
          linkDirectionalArrowRelPos={1}
          onNodeClick={handleNodeClick}
          backgroundColor="#FAF7F5"
        />
      </div>
    </div>
  );
};

export default GraphExplorer;
