'use client';

import { useState, useEffect, type ChangeEvent, type FormEvent, type ReactNode } from 'react';
import dynamic from 'next/dynamic';
import Link from 'next/link';
import LivePipelineMonitor from '@/components/LivePipelineMonitor';
import ThemeSwitcher from '@/components/ThemeSwitcher';
import type {
  AISummary,
  AgentStageEvent,
  EvalMetricsResponse,
  KnowledgeDocument,
  KnowledgeStats,
  ProfileData,
  ResearchHistoryItem,
  SearchResult,
} from '@/types';

const GraphExplorer = dynamic(() => import('@/components/GraphExplorer'), {
  ssr: false,
  loading: () => (
    <div className="editorial-card flex justify-center items-center h-[580px]">
      <div className="animate-pulse font-mono-tech text-xs uppercase tracking-widest text-[#52525B]">
        Initializing Graph Canvas...
      </div>
    </div>
  ),
});

type ActiveModule = 'search' | 'agentic' | 'knowledge' | 'graph' | 'eval' | 'history';

const SUGGESTED_QUERIES = [
  'Summarize key findings from the uploaded documents',
  'What are the compliance or security requirements?',
  'Compare the methodologies described in our files',
];

export default function HomePage() {
  const [activeModule, setActiveModule] = useState<ActiveModule>('search');

  const [query, setQuery] = useState<string>('');
  const [k, setK] = useState<number>(10);
  const [results, setResults] = useState<SearchResult[]>([]);
  const [loading, setLoading] = useState<boolean>(false);
  const [aiSummary, setAiSummary] = useState<AISummary | null>(null);
  const [aiLoading, setAiLoading] = useState<boolean>(false);
  const [explainMode, setExplainMode] = useState<boolean>(true);
  const [error, setError] = useState<string>('');
  const [searchTime, setSearchTime] = useState<number | null>(null);
  const [aiTime, setAiTime] = useState<number | null>(null);
  const [lastQuery, setLastQuery] = useState<string>('');
  const [profileData, setProfileData] = useState<ProfileData | null>(null);
  const [highlightedIdx, setHighlightedIdx] = useState<number | null>(null);

  const [agentQuery, setAgentQuery] = useState<string>('');
  const [agentRunning, setAgentRunning] = useState<boolean>(false);
  const [agentStages, setAgentStages] = useState<AgentStageEvent[]>([]);
  const [agentAnswer, setAgentAnswer] = useState<string>('');
  const [agentCitations, setAgentCitations] = useState<AISummary['citations']>([]);
  const [agentTookMs, setAgentTookMs] = useState<number | null>(null);

  const [documents, setDocuments] = useState<KnowledgeDocument[]>([]);
  const [docStats, setDocStats] = useState<KnowledgeStats>({
    total_documents: 0,
    total_chunks: 0,
    total_bytes: 0,
  });
  const [uploading, setUploading] = useState<boolean>(false);
  const [hubMessage, setHubMessage] = useState<string>('');

  const [evalData, setEvalData] = useState<EvalMetricsResponse | null>(null);
  const [evalRunning, setEvalRunning] = useState<boolean>(false);

  const [history, setHistory] = useState<ResearchHistoryItem[]>([]);

  const API_BASE_URL =
    process.env.NEXT_PUBLIC_API_BASE_URL || 'http://localhost:8000';

  useEffect(() => {
    const saved = window.localStorage.getItem('docudex_history_v1');
    if (saved) setHistory(JSON.parse(saved));
    void fetchDocuments();
    void fetchEval();
  }, []);

  const recordHistory = (q: string, mode: 'hybrid' | 'agentic', took_ms: number | null) => {
    const entry: ResearchHistoryItem = {
      query: q,
      mode,
      took_ms,
      timestamp: new Date().toLocaleTimeString(),
    };
    setHistory((prev) => {
      const updated = [entry, ...prev.filter((h) => h.query !== q || h.mode !== mode)].slice(0, 20);
      window.localStorage.setItem('docudex_history_v1', JSON.stringify(updated));
      return updated;
    });
  };

  const fetchDocuments = async () => {
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/documents`);
      if (res.ok) {
        const data = await res.json();
        setDocuments(data.documents || []);
        if (data.stats) setDocStats(data.stats);
      }
    } catch {
      // backend may not be running yet
    }
  };

  const fetchEval = async () => {
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/eval`);
      if (res.ok) {
        const data: EvalMetricsResponse = await res.json();
        setEvalData(data);
      }
    } catch {
      // ignore
    }
  };

  const executeSearch = async (searchQuery: string) => {
    const trimmed = searchQuery.trim();
    if (!trimmed) return;

    setQuery(trimmed);
    setActiveModule('search');
    setLoading(true);
    setAiLoading(true);
    setError('');
    setResults([]);
    setAiSummary(null);
    setSearchTime(null);
    setAiTime(null);
    setLastQuery(trimmed);
    setProfileData(null);
    setHighlightedIdx(null);

    const fetchSummary = async () => {
      try {
        const res = await fetch(
          `${API_BASE_URL}/api/v1/search/generate?q=${encodeURIComponent(trimmed)}`
        );
        if (res.ok) {
          const data = await res.json();
          setAiSummary({ answer: data.answer, citations: data.citations });
          setAiTime(typeof data.took_ms === 'number' ? data.took_ms : null);
        }
      } catch (err) {
        console.error('AI Generate Error:', err);
      } finally {
        setAiLoading(false);
      }
    };
    void fetchSummary();

    try {
      const endpoint = explainMode ? '/api/v1/search/explain' : '/api/v1/search';
      const response = await fetch(
        `${API_BASE_URL}${endpoint}?q=${encodeURIComponent(trimmed)}&k=${k}&profile=true`
      );
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }
      const data = await response.json();
      setResults(data.results || []);
      const took = typeof data.took_ms === 'number' ? data.took_ms : null;
      setSearchTime(took);
      setProfileData(data.profile_data || null);
      recordHistory(trimmed, 'hybrid', took);
    } catch (err) {
      console.error('Search error:', err);
      setError('Failed to connect to the local backend API (http://localhost:8000).');
    } finally {
      setLoading(false);
    }
  };

  const runAgenticResearch = (qInput: string) => {
    const trimmed = qInput.trim();
    if (!trimmed || agentRunning) return;

    setAgentQuery(trimmed);
    setActiveModule('agentic');
    setAgentRunning(true);
    setAgentStages([]);
    setAgentAnswer('');
    setAgentCitations([]);
    setAgentTookMs(null);
    setError('');

    const es = new EventSource(
      `${API_BASE_URL}/api/v1/agent/stream?q=${encodeURIComponent(trimmed)}&k=5`
    );

    es.onmessage = (evt) => {
      try {
        const payload = JSON.parse(evt.data);
        if (payload.type === 'stage') {
          setAgentStages((prev) => [
            ...prev,
            {
              stage: payload.stage,
              label: payload.label,
              status: payload.status,
              detail: payload.detail,
              duration_ms: payload.duration_ms,
              sub_questions: payload.sub_questions,
            },
          ]);
        } else if (payload.type === 'result') {
          setAgentAnswer(payload.answer || '');
          setAgentCitations(payload.citations || []);
          setAgentTookMs(typeof payload.took_ms === 'number' ? payload.took_ms : null);
          recordHistory(trimmed, 'agentic', payload.took_ms ?? null);
          setAgentRunning(false);
          es.close();
        }
      } catch {
        // ignore
      }
    };

    es.onerror = () => {
      setError('SSE stream disconnected. Ensure FastAPI backend is running on port 8000.');
      setAgentRunning(false);
      es.close();
    };
  };

  const handleUploadFile = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setHubMessage('');
    try {
      const formData = new FormData();
      formData.append('file', file);
      const res = await fetch(`${API_BASE_URL}/api/v1/documents/upload`, {
        method: 'POST',
        body: formData,
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || 'Upload failed');
      }
      const data = await res.json();
      setHubMessage(`Indexed "${data.document.filename}" (${data.document.total_chunks} chunks).`);
      await fetchDocuments();
    } catch (err) {
      setHubMessage(err instanceof Error ? err.message : 'Upload failed');
    } finally {
      setUploading(false);
      e.target.value = '';
    }
  };

  const handleDeleteDoc = async (docId: string) => {
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/documents/${docId}`, {
        method: 'DELETE',
      });
      if (res.ok) {
        await fetchDocuments();
      }
    } catch {
      // ignore
    }
  };

  const handleRunEval = async () => {
    setEvalRunning(true);
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/eval/run`, { method: 'POST' });
      if (res.ok) {
        const data: EvalMetricsResponse = await res.json();
        setEvalData(data);
      }
    } finally {
      setEvalRunning(false);
    }
  };

  const navItems: Array<{ id: ActiveModule; num: string; label: string; badge?: string; icon: ReactNode }> = [
    {
      id: 'knowledge',
      num: '01',
      label: 'Knowledge Hub',
      badge: String(docStats.total_documents),
      icon: (
        <svg className="w-4 h-4 shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.8" d="M3 7a2 2 0 012-2h4l2 2h8a2 2 0 012 2v8a2 2 0 01-2 2H5a2 2 0 01-2-2V7z" />
        </svg>
      ),
    },
    {
      id: 'search',
      num: '02',
      label: 'Hybrid Search',
      icon: (
        <svg className="w-4 h-4 shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.8" d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
        </svg>
      ),
    },
    {
      id: 'agentic',
      num: '03',
      label: 'Agentic Research',
      badge: 'SSE',
      icon: (
        <svg className="w-4 h-4 shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.8" d="M13 10V3L4 14h7v7l9-11h-7z" />
        </svg>
      ),
    },
    {
      id: 'graph',
      num: '04',
      label: 'Knowledge Graph',
      icon: (
        <svg className="w-4 h-4 shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.8" d="M7 12l3-3 3 3 4-4M8 21l4-4 4 4M3 4h18M4 4h16v12a1 1 0 01-1 1H5a1 1 0 01-1-1V4z" />
        </svg>
      ),
    },
    {
      id: 'eval',
      num: '05',
      label: 'Evaluation Center',
      icon: (
        <svg className="w-4 h-4 shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.8" d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z" />
        </svg>
      ),
    },
    {
      id: 'history',
      num: '06',
      label: 'Research History',
      badge: history.length ? String(history.length) : undefined,
      icon: (
        <svg className="w-4 h-4 shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.8" d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z" />
        </svg>
      ),
    },
  ];

  return (
    <div className="min-h-screen flex flex-col lg:flex-row text-[#18181B]">
      {/* Left Editorial Sidebar */}
      <aside
        className="w-full lg:w-64 shrink-0 border-b lg:border-b-0 lg:border-r border-[var(--border-ink)]/25 backdrop-blur-sm flex flex-col justify-between p-4"
        style={{ backgroundColor: 'var(--bg-sidebar)' }}
      >
        <div>
          <Link
            href="/"
            className="px-2 py-1.5 mb-3 lg:mb-6 lg:border-b border-[var(--border-ink)]/15 lg:pb-4 flex items-center gap-3 hover:opacity-85 transition-opacity"
            title="Back to Docudex Landing Page"
          >
            <div
              className="w-10 h-10 rounded-xl border border-[var(--border-ink)] flex items-center justify-center font-extrabold text-lg shadow-sm shrink-0 transition-colors"
              style={{
                backgroundColor: 'var(--accent-soft)',
                color: 'var(--accent-secondary)',
              }}
            >
              D
            </div>
            <div>
              <div className="text-lg font-extrabold tracking-tight text-[var(--ink-primary)] leading-tight">
                Docudex
              </div>
              <div className="font-serif-editorial italic text-xs text-[var(--ink-secondary)]">
                Search. Understand. Discover.
              </div>
            </div>
          </Link>

          <nav className="flex lg:flex-col overflow-x-auto lg:overflow-visible gap-2 lg:gap-0 lg:space-y-2 pb-1 lg:pb-0 mb-1 lg:mb-6">
            {navItems.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveModule(item.id)}
                className={`shrink-0 lg:w-full flex items-center justify-between gap-2 px-3 py-2 lg:py-2.5 rounded-xl text-xs font-semibold transition-all cursor-pointer border ${
                  activeModule === item.id
                    ? 'bg-[var(--accent-primary)] text-[var(--accent-primary-text)] border-[var(--border-ink)] shadow-[1.5px_2px_0_var(--border-ink)]'
                    : 'bg-white/80 text-[var(--ink-primary)] border-[var(--border-subtle)] hover:border-[var(--border-ink)] hover:bg-white'
                }`}
              >
                <span className="flex items-center gap-2.5">
                  <span
                    className={`w-6 h-6 rounded-full flex items-center justify-center ${
                      activeModule === item.id
                        ? 'bg-[var(--ink-primary)] text-white'
                        : 'bg-[var(--surface-muted)] text-[var(--ink-primary)]'
                    }`}
                  >
                    {item.icon}
                  </span>
                  <span>{item.label}</span>
                </span>
                {item.badge && (
                  <span
                    className={`font-mono-tech text-[10px] px-2 py-0.5 rounded-full border border-[var(--border-ink)]/20 ${
                      activeModule === item.id
                        ? 'bg-[var(--ink-primary)] text-white'
                        : 'bg-[var(--accent-tertiary-soft)] text-[var(--accent-tertiary)] font-bold'
                    }`}
                  >
                    {item.badge}
                  </span>
                )}
              </button>
            ))}
          </nav>
        </div>

        <div className="hidden lg:block pt-4 border-t border-[#27272A]/15 space-y-2">
          <div className="flex items-center justify-between text-[11px] font-mono-tech text-[#52525B] px-2">
            <span>Indexed Chunks</span>
            <strong className="text-[#18181B]">{docStats.total_chunks}</strong>
          </div>
          <div className="flex items-center justify-between text-[11px] font-mono-tech text-[#52525B] px-2">
            <span>External APIs</span>
            <span className="text-[#2E6B3E] font-semibold">Disabled (0)</span>
          </div>
        </div>
      </aside>

      {/* Main Workspace */}
      <main className="flex-1 min-w-0 p-4 sm:p-6 lg:p-10 max-w-5xl mx-auto w-full">
        {/* Editorial Header */}
        <header className="mb-7 pb-4 border-b border-[var(--border-ink)]/25 flex flex-wrap items-start justify-between gap-4">
          <div>
            <div className="font-mono-tech text-[11px] font-semibold uppercase tracking-[0.16em] text-[var(--ink-secondary)]">
              00 / Private Organization Intelligence
            </div>
            <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-[#18181B] mt-1">
              {activeModule === 'search' && 'Hybrid Search & Evidence Explorer'}
              {activeModule === 'agentic' && 'Autonomous Agentic Research'}
              {activeModule === 'knowledge' && 'Knowledge Hub'}
              {activeModule === 'graph' && 'Knowledge Graph Explorer'}
              {activeModule === 'eval' && 'Evaluation Center'}
              {activeModule === 'history' && 'Research History'}
            </h1>
            <p className="font-serif-editorial italic text-lg text-[#52525B] mt-0.5">
              100% offline retrieval across your uploaded private documents — zero data leaves this machine
            </p>
          </div>
          <ThemeSwitcher />
        </header>

        {/* MODULE: HYBRID SEARCH */}
        {activeModule === 'search' && (
          <>
            <div className="editorial-card p-4 mb-6">
              <form
                onSubmit={(e: FormEvent<HTMLFormElement>) => {
                  e.preventDefault();
                  void executeSearch(query);
                }}
                className="flex flex-col sm:flex-row gap-3"
              >
                <input
                  type="text"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Search across your uploaded private documents..."
                  className="editorial-input flex-1 px-4 py-3 rounded-xl text-sm"
                  autoFocus
                />

                <div className="flex items-center gap-2.5">
                  <div className="flex items-center editorial-input rounded-xl px-3 py-2.5">
                    <span className="font-mono-tech text-[11px] text-[#71717A] mr-2">k=</span>
                    <input
                      id="k-val"
                      type="number"
                      min={1}
                      max={100}
                      value={k}
                      onChange={(e) => setK(Number(e.target.value) || 10)}
                      className="w-10 text-center font-mono-tech text-xs font-semibold text-[#18181B] bg-transparent focus:outline-none"
                    />
                  </div>

                  <button
                    type="submit"
                    disabled={loading || !query.trim()}
                    className="editorial-btn-primary px-6 py-3 rounded-xl text-xs font-semibold cursor-pointer"
                  >
                    {loading ? 'Searching...' : 'Search'}
                  </button>
                </div>
              </form>

              <div className="flex flex-wrap items-center justify-between gap-3 mt-3 pt-3 border-t border-[#DED7D2]">
                <label
                  htmlFor="explain-mode"
                  className="inline-flex items-center gap-2 text-xs text-[#52525B] cursor-pointer select-none"
                >
                  <input
                    type="checkbox"
                    id="explain-mode"
                    checked={explainMode}
                    onChange={(e) => setExplainMode(e.target.checked)}
                    className="w-3.5 h-3.5 rounded border-[#27272A] accent-[#8C3B4A]"
                  />
                  <span>Evidence Explorer Mode</span>
                </label>

                <div className="flex flex-wrap items-center gap-1.5">
                  {SUGGESTED_QUERIES.map((sq) => (
                    <button
                      key={sq}
                      type="button"
                      onClick={() => void executeSearch(sq)}
                      className="editorial-pill text-[11px] px-2.5 py-1 rounded-full cursor-pointer"
                    >
                      {sq}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <LivePipelineMonitor
              loading={loading}
              aiLoading={aiLoading}
              searchTime={searchTime}
              aiTime={aiTime}
              profileData={profileData}
              error={error}
              resultCount={results.length}
              lastQuery={lastQuery}
            />

            {error && (
              <div className="mb-5 editorial-card p-4 border-[#8C3B4A] bg-[#F3DCE0]/40 text-[#8C3B4A] text-xs font-medium">
                {error}
              </div>
            )}

            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              <div className="lg:col-span-2 space-y-5">
                {(aiLoading || aiSummary) && (
                  <div className="editorial-card p-5">
                    <div className="flex items-center justify-between mb-3 pb-2.5 border-b border-[var(--border-subtle)]">
                      <span className="font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-[var(--accent-secondary)]">
                        Local Offline Synthesis
                      </span>
                      {aiTime !== null && !aiLoading && (
                        <span className="font-mono-tech text-xs font-semibold px-2 py-0.5 rounded-full bg-[var(--accent-tertiary-soft)] text-[var(--accent-tertiary)]">
                          {aiTime.toFixed(0)}ms
                        </span>
                      )}
                    </div>

                    {aiLoading ? (
                      <div className="space-y-2.5">
                        <div className="skeleton-box h-3.5 w-full" />
                        <div className="skeleton-box h-3.5 w-5/6" />
                      </div>
                    ) : (
                      <div className="text-sm text-[var(--ink-primary)] leading-relaxed">
                        {aiSummary?.answer?.split(/(\[\d+\])/g).map((part, idx) => {
                          const match = part.match(/\[(\d+)\]/);
                          if (match) {
                            const citNum = Number(match[1]) - 1;
                            return (
                              <button
                                key={idx}
                                type="button"
                                onClick={() => setHighlightedIdx(citNum)}
                                className="inline-block bg-[var(--accent-soft)] text-[var(--ink-primary)] border border-[var(--border-ink)]/30 px-1.5 py-0.5 rounded text-[11px] mx-0.5 font-mono-tech font-semibold cursor-pointer"
                              >
                                {part}
                              </button>
                            );
                          }
                          return part;
                        })}
                      </div>
                    )}
                  </div>
                )}

                {!loading &&
                  results.map((r, i) => (
                    <article
                      key={`${r.doc_id}-${i}`}
                      className={`editorial-card p-5 transition-all ${
                        highlightedIdx === i ? 'ring-2 ring-[var(--accent-secondary)]' : ''
                      }`}
                    >
                      <div className="flex flex-wrap items-start justify-between gap-2 mb-2">
                        <div className="text-sm font-bold text-[var(--ink-primary)]">
                          {r.source_name || r.title || 'Document'}
                          {r.page !== undefined && (
                            <span className="ml-2 text-xs font-mono-tech font-normal text-[var(--ink-muted)]">
                              — Page {r.page}
                            </span>
                          )}
                        </div>

                        <div className="flex flex-wrap items-center gap-1.5 font-mono-tech text-[10px]">
                          {r.retrieval_method && (
                            <span className="px-2 py-0.5 rounded-full bg-[var(--accent-secondary-soft)] text-[var(--accent-secondary)] font-semibold">
                              {r.retrieval_method}
                            </span>
                          )}
                          {r.initial_rank !== undefined && (
                            <span className="px-2 py-0.5 rounded-full bg-[var(--surface-muted)] border border-[var(--border-subtle)] text-[var(--ink-secondary)]">
                              Rank #{r.initial_rank}
                            </span>
                          )}
                          {r.rerank_score !== undefined && (
                            <span className="px-2 py-0.5 rounded-full bg-[var(--accent-tertiary-soft)] text-[var(--accent-tertiary)] font-semibold">
                              Rerank {r.rerank_score}
                            </span>
                          )}
                        </div>
                      </div>

                      <p className="text-xs sm:text-sm text-[var(--ink-secondary)] leading-relaxed">
                        {r.snippet || 'No snippet available.'}
                      </p>

                      {r.components && (
                        <div className="mt-4 pt-3 border-t border-[var(--border-subtle)] grid grid-cols-1 sm:grid-cols-3 gap-3 sm:gap-4">
                          <div>
                            <div className="flex justify-between text-[11px] mb-1">
                              <span className="font-semibold text-[var(--ink-primary)]">BM25</span>
                              <span className="font-mono-tech text-[var(--ink-secondary)]">
                                {r.components.bm25.toFixed(2)}
                              </span>
                            </div>
                            <div className="w-full bg-[var(--border-subtle)]/60 rounded-full h-1.5">
                              <div
                                className="h-1.5 rounded-full"
                                style={{
                                  backgroundColor: 'var(--accent-tertiary)',
                                  width: `${Math.min(100, Math.max(0, r.components.bm25 * 10))}%`,
                                }}
                              />
                            </div>
                          </div>
                          <div>
                            <div className="flex justify-between text-[11px] mb-1">
                              <span className="font-semibold text-[var(--ink-primary)]">Semantic</span>
                              <span className="font-mono-tech text-[var(--ink-secondary)]">
                                {r.components.semantic.toFixed(2)}
                              </span>
                            </div>
                            <div className="w-full bg-[var(--border-subtle)]/60 rounded-full h-1.5">
                              <div
                                className="h-1.5 rounded-full"
                                style={{
                                  backgroundColor: 'var(--accent-secondary)',
                                  width: `${Math.min(100, Math.max(0, r.components.semantic * 100))}%`,
                                }}
                              />
                            </div>
                          </div>
                          <div>
                            <div className="flex justify-between text-[11px] mb-1">
                              <span className="font-semibold text-[var(--ink-primary)]">Graph</span>
                              <span className="font-mono-tech text-[var(--ink-secondary)]">
                                {r.components.graph.toFixed(2)}
                              </span>
                            </div>
                            <div className="w-full bg-[var(--border-subtle)]/60 rounded-full h-1.5">
                              <div
                                className="h-1.5 rounded-full"
                                style={{
                                  backgroundColor: 'var(--accent-primary)',
                                  width: `${Math.min(100, Math.max(0, r.components.graph * 100))}%`,
                                }}
                              />
                            </div>
                          </div>
                        </div>
                      )}
                    </article>
                  ))}
              </div>

              <div className="space-y-5">
                {aiSummary?.citations && aiSummary.citations.length > 0 && (
                  <div className="editorial-card p-4">
                    <div className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-secondary)] mb-3">
                      Evidence Explorer ({aiSummary.citations.length} Sources)
                    </div>
                    <div className="space-y-2.5">
                      {aiSummary.citations.map((c, i) => (
                        <button
                          key={i}
                          type="button"
                          onClick={() => setHighlightedIdx(i)}
                          className="w-full text-left p-3 rounded-xl bg-[var(--surface-muted)]/60 hover:bg-[var(--accent-soft)]/50 border border-[var(--border-subtle)] transition-colors cursor-pointer"
                        >
                          <div className="text-xs font-semibold text-[var(--ink-primary)] mb-1">
                            <span className="font-mono-tech text-[var(--accent-secondary)] mr-1.5">
                              [{c.id}]
                            </span>
                            {c.source}
                          </div>
                          {c.text && (
                            <p className="text-[11px] text-[var(--ink-secondary)] line-clamp-2">{c.text}</p>
                          )}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          </>
        )}

        {/* MODULE: AGENTIC RESEARCH (SSE) */}
        {activeModule === 'agentic' && (
          <div className="space-y-5">
            <div className="editorial-card p-4">
              <form
                onSubmit={(e: FormEvent<HTMLFormElement>) => {
                  e.preventDefault();
                  runAgenticResearch(agentQuery);
                }}
                className="flex flex-col sm:flex-row gap-3"
              >
                <input
                  type="text"
                  value={agentQuery}
                  onChange={(e) => setAgentQuery(e.target.value)}
                  placeholder="Ask a multi-step question across your private documents..."
                  className="editorial-input flex-1 px-4 py-3 rounded-xl text-sm"
                />
                <button
                  type="submit"
                  disabled={agentRunning || !agentQuery.trim()}
                  className="editorial-btn-primary px-6 py-3 rounded-xl text-xs font-semibold cursor-pointer"
                >
                  {agentRunning ? 'Streaming SSE...' : 'Run Agentic Research'}
                </button>
              </form>
              <div className="flex flex-wrap gap-1.5 mt-3 pt-3 border-t border-[#DED7D2]">
                {SUGGESTED_QUERIES.map((sq) => (
                  <button
                    key={sq}
                    type="button"
                    onClick={() => runAgenticResearch(sq)}
                    className="editorial-pill text-[11px] px-2.5 py-1 rounded-full cursor-pointer"
                  >
                    {sq}
                  </button>
                ))}
              </div>
            </div>

            {agentStages.length > 0 && (
              <div className="editorial-card p-5">
                <div className="flex items-center justify-between mb-4 pb-2 border-b border-[var(--border-subtle)]">
                  <span className="font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-secondary)]">
                    Live Agentic Execution Workflow (SSE)
                  </span>
                  {agentTookMs !== null && (
                    <span className="font-mono-tech text-xs font-semibold px-2 py-0.5 rounded-full bg-[var(--accent-tertiary-soft)] text-[var(--accent-tertiary)]">
                      Total: {agentTookMs}ms
                    </span>
                  )}
                </div>
                <div className="space-y-3">
                  {agentStages.map((st, idx) => (
                    <div
                      key={`${st.stage}-${idx}`}
                      className="flex items-start justify-between gap-4 p-3.5 rounded-xl bg-[var(--surface-muted)]/50 border border-[var(--border-subtle)]"
                    >
                      <div>
                        <div className="flex items-center gap-2">
                          <span className="text-xs font-bold text-[var(--ink-primary)]">{st.label}</span>
                          <span
                            className="text-[10px] font-mono-tech px-2 py-0.5 rounded-full font-semibold"
                            style={{
                              backgroundColor:
                                st.status === 'retried'
                                  ? 'var(--accent-tertiary-soft)'
                                  : 'var(--accent-secondary-soft)',
                              color:
                                st.status === 'retried'
                                  ? 'var(--accent-tertiary)'
                                  : 'var(--accent-secondary)',
                            }}
                          >
                            {st.status === 'retried' ? 'Self-Corrected (Retry)' : 'Completed'}
                          </span>
                        </div>
                        <p className="text-xs text-[var(--ink-secondary)] mt-1">{st.detail}</p>
                      </div>
                      <span className="font-mono-tech text-xs font-semibold text-[var(--accent-secondary)] shrink-0">
                        {st.duration_ms}ms
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {agentAnswer && (
              <div className="editorial-card p-5">
                <div className="font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-[var(--accent-secondary)] mb-2">
                  Grounded Local Report
                </div>
                <p className="text-sm text-[var(--ink-primary)] leading-relaxed mb-4">{agentAnswer}</p>
                {agentCitations && agentCitations.length > 0 && (
                  <div className="pt-3 border-t border-[var(--border-subtle)] space-y-2.5">
                    <div className="text-[10px] font-mono-tech uppercase text-[var(--ink-secondary)]">
                      Evidence Explorer Citations
                    </div>
                    {agentCitations.map((c, idx) => (
                      <div key={idx} className="p-3 rounded-xl bg-[var(--surface-muted)]/50 border border-[var(--border-subtle)] text-xs">
                        <div className="font-semibold text-[var(--ink-primary)]">
                          <span className="font-mono-tech text-[var(--accent-secondary)] mr-1.5">[{c.id}]</span>
                          {c.source} {c.page ? `— Page ${c.page}` : ''}
                          {c.retrieval_method && (
                            <span className="ml-2 font-mono-tech text-[10px] text-[var(--accent-tertiary)]">
                              ({c.retrieval_method}, rank #{c.initial_rank})
                            </span>
                          )}
                        </div>
                        {c.text && <p className="text-[11px] text-[var(--ink-secondary)] mt-1">{c.text}</p>}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* MODULE: KNOWLEDGE HUB */}
        {activeModule === 'knowledge' && (
          <div className="space-y-5">
            <div className="editorial-card p-5 flex flex-wrap items-center justify-between gap-4">
              <div>
                <h2 className="text-sm font-bold text-[#18181B]">
                  Upload Private Organization Documents
                </h2>
                <p className="text-xs text-[#52525B] mt-0.5">
                  Supports PDF, DOCX, TXT, Markdown, and HTML. Indexed locally with zero external APIs.
                </p>
              </div>
              <label className="editorial-btn-primary px-5 py-2.5 rounded-xl text-xs font-semibold cursor-pointer">
                {uploading ? 'Indexing...' : 'Upload Private Document'}
                <input
                  type="file"
                  accept=".pdf,.docx,.txt,.md,.markdown,.html,.htm"
                  onChange={(e) => void handleUploadFile(e)}
                  className="hidden"
                />
              </label>
            </div>

            {hubMessage && (
              <div className="editorial-card p-3.5 bg-[#DCF0DF]/50 border-[#2E6B3E] text-[#2E6B3E] text-xs font-medium">
                {hubMessage}
              </div>
            )}

            <div className="editorial-card overflow-hidden">
              <div className="px-4 py-3 border-b border-[#DED7D2] bg-[#FDFCFB] flex justify-between text-xs font-semibold text-[#18181B]">
                <span>Indexed Documents ({documents.length})</span>
                <span className="font-mono-tech text-[#52525B]">
                  {docStats.total_chunks} total chunks
                </span>
              </div>
              <div className="divide-y divide-[#DED7D2]">
                {documents.map((doc) => (
                  <div
                    key={doc.doc_id}
                    className="px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs"
                  >
                    <div>
                      <div className="font-semibold text-[#18181B]">{doc.filename}</div>
                      <div className="font-mono-tech text-[11px] text-[#71717A] mt-0.5">
                        {doc.file_type.toUpperCase()} · {doc.total_chunks} chunks ·{' '}
                        {(doc.size_bytes / 1024).toFixed(1)} KB
                      </div>
                    </div>
                    <div className="flex items-center gap-3">
                      <span className="px-2.5 py-0.5 rounded-full bg-[var(--accent-secondary-soft)] text-[var(--accent-secondary)] font-mono-tech text-[10px] font-semibold">
                        {doc.status}
                      </span>
                      <button
                        type="button"
                        onClick={() => void handleDeleteDoc(doc.doc_id)}
                        className="text-[var(--accent-tertiary)] hover:underline text-xs font-semibold cursor-pointer"
                      >
                        Delete
                      </button>
                    </div>
                  </div>
                ))}
                {documents.length === 0 && (
                  <div className="p-10 text-center text-xs text-[#52525B]">
                    No private documents uploaded yet. Click &quot;Upload Private Document&quot; to index your files locally.
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {/* MODULE: KNOWLEDGE GRAPH */}
        {activeModule === 'graph' && <GraphExplorer />}

        {/* MODULE: EVALUATION CENTER */}
        {activeModule === 'eval' && (
          <div className="space-y-5">
            <div className="editorial-card p-5 flex flex-wrap items-center justify-between gap-4">
              <div>
                <h2 className="text-sm font-bold text-[#18181B]">
                  Retrieval &amp; RAGAS Evaluation Center
                </h2>
                <p className="text-xs text-[#52525B] mt-0.5">
                  Benchmark Hybrid RRF vs. Vector-only &amp; BM25-only retrieval on your local corpus.
                </p>
              </div>
              <button
                type="button"
                onClick={() => void handleRunEval()}
                disabled={evalRunning}
                className="editorial-btn-primary px-5 py-2.5 rounded-xl text-xs font-semibold cursor-pointer"
              >
                {evalRunning ? 'Running Benchmark...' : 'Run Live Benchmark'}
              </button>
            </div>

            {evalData && (
              <>
                {evalData.hit_rate !== undefined && (
                  <div className="editorial-card p-4 flex flex-wrap gap-6 text-xs font-mono-tech">
                    <span>
                      Live Hit Rate: <strong className="text-[#2E6B3E]">{(evalData.hit_rate * 100).toFixed(0)}%</strong>
                    </span>
                    <span>
                      Avg Latency: <strong className="text-[#8C3B4A]">{evalData.avg_latency_ms}ms</strong>
                    </span>
                    <span>
                      Corpus Chunks: <strong className="text-[#18181B]">{evalData.corpus_stats.total_chunks}</strong>
                    </span>
                  </div>
                )}

                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                  {Object.entries(evalData.metrics.retrieval).map(([name, m]) => (
                    <div key={name} className="editorial-card p-4">
                      <div className="font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-[var(--accent-secondary)] mb-3">
                        {name.replace('_', ' ')}
                      </div>
                      <div className="space-y-2 text-xs font-mono-tech">
                        <div className="flex justify-between">
                          <span className="text-[var(--ink-secondary)]">MRR@10</span>
                          <strong className="text-[var(--ink-primary)]">{m.mrr_at_10}</strong>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-[var(--ink-secondary)]">NDCG@10</span>
                          <strong className="text-[var(--ink-primary)]">{m.ndcg_at_10}</strong>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-[var(--ink-secondary)]">Recall@10</span>
                          <strong className="text-[var(--accent-tertiary)]">{m.recall_at_10}</strong>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-[var(--ink-secondary)]">Avg Latency</span>
                          <span className="text-[var(--accent-secondary)]">{m.avg_latency_ms}ms</span>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>

                <div className="editorial-card p-5">
                  <div className="font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-[#52525B] mb-3">
                    RAGAS Answer Quality Metrics
                  </div>
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                    {Object.entries(evalData.metrics.ragas).map(([metric, val]) => (
                      <div key={metric} className="p-3.5 rounded-xl bg-[var(--surface-muted)]/60 border border-[var(--border-subtle)]">
                        <div className="text-[10px] font-mono-tech uppercase text-[var(--ink-muted)]">
                          {metric.replace('_', ' ')}
                        </div>
                        <div className="text-xl font-mono-tech font-bold text-[var(--accent-secondary)] mt-1">
                          {(val * 100).toFixed(0)}%
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </>
            )}
          </div>
        )}

        {/* MODULE: RESEARCH HISTORY */}
        {activeModule === 'history' && (
          <div className="editorial-card overflow-hidden">
            <div className="px-4 py-3 border-b border-[#DED7D2] bg-[#FDFCFB] flex justify-between items-center text-xs font-semibold text-[#18181B]">
              <span>Saved Research History ({history.length})</span>
              {history.length > 0 && (
                <button
                  type="button"
                  onClick={() => {
                    setHistory([]);
                    localStorage.removeItem('docudex_history_v1');
                  }}
                  className="text-[#8C3B4A] hover:underline cursor-pointer"
                >
                  Clear History
                </button>
              )}
            </div>
            <div className="divide-y divide-[#DED7D2]">
              {history.map((item, idx) => (
                <div
                  key={idx}
                  className="px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs"
                >
                  <div>
                    <div className="font-semibold text-[#18181B]">{item.query}</div>
                    <div className="font-mono-tech text-[11px] text-[#71717A] mt-0.5">
                      {item.mode.toUpperCase()} · {item.timestamp}
                      {item.took_ms !== null ? ` · ${item.took_ms}ms` : ''}
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() =>
                      item.mode === 'agentic'
                        ? runAgenticResearch(item.query)
                        : void executeSearch(item.query)
                    }
                    className="editorial-pill px-3 py-1 rounded-full text-xs font-semibold cursor-pointer"
                  >
                    Re-run
                  </button>
                </div>
              ))}
              {history.length === 0 && (
                <div className="p-10 text-center text-xs text-[#52525B]">
                  No research history yet. Run a Hybrid Search or Agentic Research query.
                </div>
              )}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
