'use client';

import { useEffect, useState, useSyncExternalStore } from 'react';

export interface GlossaryEntry {
  term: string;
  short: string;
  detail: string;
  group: 'Retrieval' | 'Fusion & Rerank' | 'Storage & Graph';
}

export const GLOSSARY_ENTRIES: Record<string, GlossaryEntry> = {
  bm25: {
    term: 'BM25 (Okapi BM25)',
    short: 'Exact keyword & acronym scoring with term-frequency saturation.',
    detail:
      'Ranks documents by matching exact query words, rewarding rare terms (IDF) while preventing long documents or repeated spam from dominating.',
    group: 'Retrieval',
  },
  rrf: {
    term: 'Weighted RRF (Reciprocal Rank Fusion)',
    short: 'Combines BM25 and Semantic ranks without score-scale distortion.',
    detail:
      'Instead of adding incompatible raw scores, RRF scores each result by w / (60 + rank) across retrievers so consensus hits rise to #1.',
    group: 'Fusion & Rerank',
  },
  dbsf: {
    term: 'DBSF (Distribution-Based Score Fusion)',
    short: 'Normalizes scores using mean ± 3σ before weighted blending.',
    detail:
      'Preserves strong exact-match spikes by scaling each retriever’s distribution into [0, 1] via μ ± 3σ.',
    group: 'Fusion & Rerank',
  },
  'cross-encoder': {
    term: 'Budgeted Cross-Encoder',
    short: 'Jointly scores [query, passage] pairs within a 700ms cap.',
    detail:
      'Reads query and passage together for high-precision reranking, blended with proper-case disambiguation (e.g., ReAct vs react).',
    group: 'Fusion & Rerank',
  },
  mmr: {
    term: 'MMR (Maximal Marginal Relevance)',
    short: 'Balances relevance with diversity to remove near-duplicate chunks.',
    detail:
      'Penalizes candidates that are too similar to already-selected passages so top-K results cover distinct facts.',
    group: 'Fusion & Rerank',
  },
  fts5: {
    term: 'SQLite FTS5 (WAL Mode)',
    short: 'Persistent on-disk full-text BM25 index with prefix matching.',
    detail:
      'Stores searchable tokens in SQLite Write-Ahead Log mode for fast lexical queries and <mark> highlighted snippets.',
    group: 'Storage & Graph',
  },
  hnsw: {
    term: 'FAISS FlatIP → HNSW-SQ8',
    short: 'Exact vector search below 10k chunks; int8 quantized ANN at scale.',
    detail:
      'Automatically switches from exact cosine scan to memory-efficient 8-bit HNSW graphs as the corpus grows.',
    group: 'Storage & Graph',
  },
  pagerank: {
    term: 'O(E) PageRank',
    short: 'Graph authority score propagated across document–concept links.',
    detail:
      'Identifies central, well-connected documents in your Knowledge Graph and provides a subtle authority boost during ranking.',
    group: 'Storage & Graph',
  },
};

interface TooltipState {
  key: string | null;
  x: number;
  y: number;
  sticky: boolean;
}

let currentTooltip: TooltipState = { key: null, x: 0, y: 0, sticky: false };
const listeners = new Set<() => void>();
let openTimer: ReturnType<typeof setTimeout> | null = null;
let closeTimer: ReturnType<typeof setTimeout> | null = null;

function emit() {
  listeners.forEach((l) => l());
}

function subscribe(cb: () => void) {
  listeners.add(cb);
  return () => {
    listeners.delete(cb);
  };
}

function getSnapshot() {
  return currentTooltip;
}

export function showTermTooltip(key: string, rect: DOMRect, sticky = false) {
  if (closeTimer) clearTimeout(closeTimer);
  if (openTimer) clearTimeout(openTimer);
  const delay = currentTooltip.key ? 60 : 320;
  openTimer = setTimeout(() => {
    currentTooltip = {
      key,
      x: Math.min(window.innerWidth - 280, Math.max(12, rect.left)),
      y: Math.min(window.innerHeight - 130, rect.bottom + 8),
      sticky,
    };
    emit();
  }, delay);
}

export function hideTermTooltip(immediate = false) {
  if (openTimer) clearTimeout(openTimer);
  if (closeTimer) clearTimeout(closeTimer);
  if (immediate) {
    currentTooltip = { key: null, x: 0, y: 0, sticky: false };
    emit();
    return;
  }
  closeTimer = setTimeout(() => {
    currentTooltip = { key: null, x: 0, y: 0, sticky: false };
    emit();
  }, 450);
}

export function Term({
  id,
  children,
  onOpenGlossary,
}: {
  id: keyof typeof GLOSSARY_ENTRIES;
  children: React.ReactNode;
  onOpenGlossary?: (termKey: string) => void;
}) {
  return (
    <span
      tabIndex={0}
      role="button"
      data-term={String(id)}
      onMouseEnter={(e) => showTermTooltip(String(id), e.currentTarget.getBoundingClientRect())}
      onMouseLeave={() => hideTermTooltip(false)}
      onFocus={(e) => showTermTooltip(String(id), e.currentTarget.getBoundingClientRect(), true)}
      onBlur={() => hideTermTooltip(false)}
      onClick={() => onOpenGlossary?.(String(id))}
      className="underline decoration-dotted decoration-[var(--accent-secondary)] underline-offset-4 cursor-help font-semibold text-[var(--ink-primary)] hover:text-[var(--accent-secondary)]"
    >
      {children}
    </span>
  );
}

export function TooltipLayer({ onOpenGlossary }: { onOpenGlossary: (key: string) => void }) {
  const state = useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
  const entry = state.key ? GLOSSARY_ENTRIES[state.key] : null;
  if (!entry) return null;

  return (
    <div
      role="tooltip"
      onMouseEnter={() => {
        if (closeTimer) clearTimeout(closeTimer);
      }}
      onMouseLeave={() => hideTermTooltip(false)}
      style={{ left: state.x, top: state.y }}
      className="fixed z-50 w-64 p-3 rounded-xl border border-[var(--border-ink)] bg-[var(--surface-paper)] shadow-lg text-xs space-y-1.5"
    >
      <div className="flex items-center justify-between gap-2">
        <span className="font-bold text-[var(--ink-primary)]">{entry.term}</span>
        <span className="font-mono-tech text-[9px] px-1.5 py-0.5 rounded bg-[var(--accent-soft)] text-[var(--ink-primary)]">
          {entry.group}
        </span>
      </div>
      <p className="text-[11px] text-[var(--ink-secondary)] leading-relaxed">{entry.short}</p>
      <button
        type="button"
        onClick={() => {
          const k = state.key!;
          hideTermTooltip(true);
          onOpenGlossary(k);
        }}
        className="text-[10px] font-mono-tech font-semibold text-[var(--accent-secondary)] hover:underline cursor-pointer"
      >
        Open in Glossary →
      </button>
    </div>
  );
}

export function GlossaryDrawer({
  open,
  activeKey,
  onClose,
}: {
  open: boolean;
  activeKey: string | null;
  onClose: () => void;
}) {
  const [filter, setFilter] = useState('');

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  const entries = Object.entries(GLOSSARY_ENTRIES).filter(([, v]) => {
    if (!filter.trim()) return true;
    const f = filter.toLowerCase();
    return v.term.toLowerCase().includes(f) || v.short.toLowerCase().includes(f) || v.detail.toLowerCase().includes(f);
  });

  return (
    <div
      className="fixed inset-y-0 right-0 z-50 w-full max-w-md border-l border-[var(--border-ink)] bg-[var(--surface-paper)] shadow-2xl flex flex-col"
      role="dialog"
      aria-label="Search & IR Glossary"
    >
      <div className="flex items-center justify-between px-5 py-4 border-b border-[var(--border-subtle)]">
        <div>
          <div className="font-mono-tech text-[10px] uppercase font-bold text-[var(--accent-secondary)]">
            Docudex Reference
          </div>
          <h2 className="text-base font-bold text-[var(--ink-primary)]">Hybrid Search Glossary</h2>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="px-2.5 py-1 rounded-lg border border-[var(--border-subtle)] text-xs font-mono-tech cursor-pointer"
        >
          Close ✕
        </button>
      </div>

      <div className="p-4 border-b border-[var(--border-subtle)]">
        <input
          type="text"
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
          placeholder="Filter terms (e.g. BM25, RRF, PageRank)..."
          className="editorial-input w-full px-3 py-2 rounded-lg text-xs"
        />
      </div>

      <div className="flex-1 overflow-y-auto p-4 space-y-3">
        {entries.map(([key, item]) => (
          <div
            key={key}
            className={`p-3.5 rounded-xl border transition-all space-y-1.5 ${
              activeKey === key
                ? 'border-[var(--accent-secondary)] bg-[var(--accent-secondary-soft)]/30'
                : 'border-[var(--border-subtle)] bg-[var(--surface-muted)]/25'
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-bold text-[var(--ink-primary)]">{item.term}</span>
              <span className="font-mono-tech text-[10px] px-2 py-0.5 rounded-full bg-[var(--accent-soft)] text-[var(--ink-primary)]">
                {item.group}
              </span>
            </div>
            <p className="text-xs font-medium text-[var(--ink-primary)]">{item.short}</p>
            <p className="text-[11px] text-[var(--ink-secondary)] leading-relaxed">{item.detail}</p>
          </div>
        ))}
      </div>
    </div>
  );
}
