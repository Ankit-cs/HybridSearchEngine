'use client';

import { useState, useEffect, type ChangeEvent, type FormEvent, type ReactNode } from 'react';
import dynamic from 'next/dynamic';
import Link from 'next/link';
import LivePipelineMonitor from '@/components/LivePipelineMonitor';
import ThemeSwitcher from '@/components/ThemeSwitcher';
import PinBar, { type PinnedSearchRun } from '@/components/PinBar';
import { GlossaryDrawer, Term, TooltipLayer } from '@/components/GlossaryTooltip';
import EmptyCanvas from '@/components/EmptyCanvas';
import ContextMenu, { type ContextMenuItem } from '@/components/ContextMenu';
import PresentBar from '@/components/PresentBar';
import type {
  AISummary,
  AgentStageEvent,
  CitationVerification,
  ComparisonRow,
  ContradictionItem,
  EvalMetricsResponse,
  ExtractedTable,
  InferenceTelemetry,
  KnowledgeDocument,
  KnowledgeStats,
  ProfileData,
  ResearchGapItem,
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
  const [searchMeta, setSearchMeta] = useState<{
    alpha?: number;
    routing_reason?: string;
    cache_hit?: boolean;
    cache_hit_rate?: number;
  } | null>(null);
  const [feedbackSent, setFeedbackSent] = useState<Record<string, 'up' | 'down'>>({});
  const [highlightedIdx, setHighlightedIdx] = useState<number | null>(null);
  const [previewDoc, setPreviewDoc] = useState<{
    doc_id?: string | number;
    title: string;
    page?: number;
    content: string;
    method?: string;
  } | null>(null);
  const [relatedDocs, setRelatedDocs] = useState<SearchResult[]>([]);
  const [loadingRelated, setLoadingRelated] = useState<boolean>(false);

  const [filterCategory, setFilterCategory] = useState<string>('all');
  const [filterFileType, setFilterFileType] = useState<string>('all');
  const [sortBy, setSortBy] = useState<string>('relevance');
  const [retrievalMode, setRetrievalMode] = useState<string>('hybrid');
  const [fusionMode, setFusionMode] = useState<string>('rrf');
  const [responseLang, setResponseLang] = useState<string>('en');
  const [translating, setTranslating] = useState<boolean>(false);
  const [translatedTexts, setTranslatedTexts] = useState<Record<string, string>>({});
  const [pinnedRun, setPinnedRun] = useState<PinnedSearchRun | null>(null);
  const [glossaryOpen, setGlossaryOpen] = useState<boolean>(false);
  const [glossaryKey, setGlossaryKey] = useState<string | null>(null);
  const [presentMode, setPresentMode] = useState<boolean>(false);
  const [contextMenu, setContextMenu] = useState<{
    x: number;
    y: number;
    result: SearchResult;
  } | null>(null);
  const [compareAllModes, setCompareAllModes] = useState<boolean>(false);
  const [compareLoading, setCompareLoading] = useState<boolean>(false);
  const [compareResults, setCompareResults] = useState<{
    bm25: { results: SearchResult[]; took_ms: number | null };
    semantic: { results: SearchResult[]; took_ms: number | null };
    hybrid: { results: SearchResult[]; took_ms: number | null };
  } | null>(null);
  const [expandedCompareKey, setExpandedCompareKey] = useState<string | null>(null);
  const [inspectedCompareItem, setInspectedCompareItem] = useState<{
    modeLabel: string;
    rank: number;
    item: SearchResult;
  } | null>(null);
  const [searchPage, setSearchPage] = useState<number>(1);
  const [totalPages, setTotalPages] = useState<number>(1);
  const [totalResults, setTotalResults] = useState<number>(0);
  const [dynamicSuggestions, setDynamicSuggestions] = useState<string[]>([]);
  const [corpusAnalytics, setCorpusAnalytics] = useState<{
    by_file_type?: Record<string, number>;
    by_category?: Record<string, number>;
    avg_chunks_per_doc?: number;
    top_keywords?: { term: string; doc_freq: number }[];
    faiss_ready?: boolean;
  } | null>(null);
  const [poolTemplate, setPoolTemplate] = useState<{
    rows_count: number;
    csv: string;
  } | null>(null);
  const [loadingPool, setLoadingPool] = useState<boolean>(false);

  const [agentQuery, setAgentQuery] = useState<string>('');
  const [agentRunning, setAgentRunning] = useState<boolean>(false);
  const [agentStages, setAgentStages] = useState<AgentStageEvent[]>([]);
  const [agentAnswer, setAgentAnswer] = useState<string>('');
  const [agentCitations, setAgentCitations] = useState<AISummary['citations']>([]);
  const [agentComparison, setAgentComparison] = useState<ComparisonRow[]>([]);
  const [agentVerification, setAgentVerification] = useState<CitationVerification[]>([]);
  const [agentContradictions, setAgentContradictions] = useState<ContradictionItem[]>([]);
  const [agentGaps, setAgentGaps] = useState<ResearchGapItem[]>([]);
  const [agentTables, setAgentTables] = useState<ExtractedTable[]>([]);
  const [agentTelemetry, setAgentTelemetry] = useState<InferenceTelemetry | null>(null);
  const [agentTookMs, setAgentTookMs] = useState<number | null>(null);

  const [documents, setDocuments] = useState<KnowledgeDocument[]>([]);
  const [docStats, setDocStats] = useState<KnowledgeStats>({
    total_documents: 0,
    total_chunks: 0,
    total_tables: 0,
    total_bytes: 0,
  });
  const [docCategory, setDocCategory] = useState<string>('Private Docs');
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

  // Speculative prefetching (180ms debounce) so results are pre-warmed in backend cache
  useEffect(() => {
    const trimmed = query.trim();
    if (trimmed.length < 3 || activeModule !== 'search') return;
    const timer = setTimeout(() => {
      void fetch(
        `${API_BASE_URL}/api/v1/search?q=${encodeURIComponent(trimmed)}&k=${k}&profile=true`
      ).catch(() => {});
    }, 180);
    return () => clearTimeout(timer);
  }, [query, k, activeModule, API_BASE_URL]);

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

  const translateResponses = async (targetLang: string) => {
    setResponseLang(targetLang);
    if (targetLang === 'en') {
      setTranslatedTexts({});
      return;
    }
    const pool: string[] = [];
    if (aiSummary?.answer) pool.push(aiSummary.answer);
    if (agentAnswer) pool.push(agentAnswer);
    for (const r of results) {
      if (r.snippet) pool.push(r.snippet);
    }
    if (compareResults) {
      for (const col of [compareResults.bm25, compareResults.semantic, compareResults.hybrid]) {
        for (const item of col.results.slice(0, 4)) {
          if (item.snippet) pool.push(item.snippet);
        }
      }
    }
    const uniquePool = Array.from(new Set(pool)).slice(0, 8);
    if (uniquePool.length === 0) return;

    setTranslating(true);
    try {
      const resp = await fetch(`${API_BASE_URL}/api/v1/search/translate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ texts: uniquePool, target_lang: targetLang }),
      });
      if (resp.ok) {
        const data = await resp.json();
        const nextMap: Record<string, string> = {};
        uniquePool.forEach((orig, idx) => {
          if (data.translations?.[idx]) {
            nextMap[orig] = data.translations[idx];
          }
        });
        setTranslatedTexts(nextMap);
      }
    } catch (err) {
      console.error('Translation error:', err);
    } finally {
      setTranslating(false);
    }
  };

  const tText = (orig?: string) => {
    if (!orig) return '';
    if (responseLang === 'en') return orig;
    return translatedTexts[orig] || orig;
  };

  const executeComparison = async (searchQuery: string) => {
    const trimmed = searchQuery.trim();
    if (!trimmed) return;
    setQuery(trimmed);
    setActiveModule('search');
    setCompareLoading(true);
    setError('');
    try {
      const fetchOne = async (mode: 'bm25' | 'semantic' | 'hybrid') => {
        const qs = new URLSearchParams({
          q: trimmed,
          k: String(k),
          category: filterCategory,
          file_type: filterFileType,
          sort_by: sortBy,
          retrieval_mode: mode,
          fusion_mode: fusionMode,
          page: '1',
          page_size: String(k),
        });
        const resp = await fetch(`${API_BASE_URL}/api/v1/search?${qs.toString()}`);
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();
        return {
          results: (data.results || []) as SearchResult[],
          took_ms: typeof data.took_ms === 'number' ? data.took_ms : null,
        };
      };
      const [bm25, semantic, hybrid] = await Promise.all([
        fetchOne('bm25'),
        fetchOne('semantic'),
        fetchOne('hybrid'),
      ]);
      setCompareResults({ bm25, semantic, hybrid });
    } catch (err) {
      console.error('Comparison error:', err);
      setError('Failed to run 3-mode comparison against http://localhost:8000.');
    } finally {
      setCompareLoading(false);
    }
  };

  const executeSearch = async (searchQuery: string, modeOverride?: string) => {
    const trimmed = searchQuery.trim();
    if (!trimmed) return;

    const activeMode = modeOverride ?? retrievalMode;
    if (compareAllModes && !modeOverride) {
      await executeComparison(trimmed);
      return;
    }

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
    setSearchMeta(null);
    setFeedbackSent({});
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
      const qs = new URLSearchParams({
        q: trimmed,
        k: String(k),
        profile: 'true',
        category: filterCategory,
        file_type: filterFileType,
        sort_by: sortBy,
        retrieval_mode: activeMode,
        fusion_mode: fusionMode,
        page: String(searchPage),
        page_size: String(k),
      });
      const response = await fetch(`${API_BASE_URL}${endpoint}?${qs.toString()}`);
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }
      const data = await response.json();
      setResults(data.results || []);
      setTotalPages(data.total_pages || 1);
      setTotalResults(data.total_results ?? (data.results?.length || 0));
      const took = typeof data.took_ms === 'number' ? data.took_ms : null;
      setSearchTime(took);
      setProfileData(data.profile_data || null);
      setSearchMeta({
        alpha: data.alpha,
        routing_reason: data.routing_reason,
        cache_hit: data.cache_hit,
        cache_hit_rate: data.cache_hit_rate,
      });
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
    setAgentComparison([]);
    setAgentVerification([]);
    setAgentContradictions([]);
    setAgentGaps([]);
    setAgentTables([]);
    setAgentTelemetry(null);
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
        } else if (payload.type === 'token') {
          setAgentAnswer((prev) => prev + (payload.token || ''));
          if (payload.telemetry) setAgentTelemetry(payload.telemetry);
        } else if (payload.type === 'result') {
          setAgentAnswer(payload.answer || '');
          setAgentCitations(payload.citations || []);
          setAgentComparison(payload.comparison_matrix || []);
          setAgentVerification(payload.citation_verification || []);
          setAgentContradictions(payload.contradictions || []);
          setAgentGaps(payload.research_gaps || []);
          setAgentTables(payload.tables || []);
          if (payload.inference_telemetry) setAgentTelemetry(payload.inference_telemetry);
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
      formData.append('category', docCategory);
      const res = await fetch(`${API_BASE_URL}/api/v1/documents/upload`, {
        method: 'POST',
        body: formData,
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || 'Upload failed');
      }
      const data = await res.json();
      if (data.document?.duplicate) {
        setHubMessage(`"${data.document.filename}" is already indexed (SHA-256 duplicate skipped).`);
      } else {
        setHubMessage(`Indexed "${data.document.filename}" (${data.document.total_chunks} chunks).`);
      }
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

  const handleFeedback = async (docId: string | number, relevant: boolean) => {
    const key = String(docId);
    setFeedbackSent((prev) => ({ ...prev, [key]: relevant ? 'up' : 'down' }));
    try {
      await fetch(`${API_BASE_URL}/api/v1/search/feedback`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ doc_id: key, relevant }),
      });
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

  const openGlossary = (key: string) => {
    setGlossaryKey(key);
    setGlossaryOpen(true);
  };

  const currentRunSnapshot: PinnedSearchRun | null =
    !compareAllModes && results.length > 0
      ? {
          label: lastQuery || query,
          query: lastQuery || query,
          mode: retrievalMode,
          fusion: fusionMode,
          latencyMs: searchTime,
          resultCount: totalResults || results.length,
          topScore: Number(results[0]?.score ?? 0),
        }
      : null;

  return (
    <div className="min-h-screen flex flex-col text-[#18181B]">
      <PresentBar
        active={presentMode}
        activeModule={activeModule}
        query={lastQuery || query}
        docCount={docStats.total_documents}
        onExit={() => setPresentMode(false)}
      />
      <div className="flex-1 flex flex-col lg:flex-row">
      {/* Left Editorial Sidebar */}
      {!presentMode && (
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
      )}

      {/* Main Workspace */}
      <main className={`flex-1 min-w-0 p-4 sm:p-6 lg:p-10 mx-auto w-full ${presentMode ? 'max-w-6xl' : 'max-w-5xl'}`}>
        {/* Editorial Header */}
        {!presentMode && (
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
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setGlossaryKey(null);
                setGlossaryOpen(true);
              }}
              className="px-3 py-1.5 rounded-xl border border-[var(--border-ink)]/25 bg-[var(--surface-paper)] text-xs font-mono-tech font-semibold text-[var(--ink-primary)] hover:bg-[var(--accent-soft)]/50 cursor-pointer"
            >
              Glossary
            </button>
            <button
              type="button"
              onClick={() => setPresentMode(true)}
              className="px-3 py-1.5 rounded-xl border border-[var(--border-ink)]/25 bg-[var(--accent-soft)] text-xs font-mono-tech font-semibold text-[var(--ink-primary)] hover:opacity-90 cursor-pointer"
              title="Hide sidebar for clean live demo presentation"
            >
              Present
            </button>
            <ThemeSwitcher />
          </div>
        </header>
        )}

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
                <div className="flex flex-wrap items-center gap-3">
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

                  <select
                    aria-label="Filter by category"
                    value={filterCategory}
                    onChange={(e) => setFilterCategory(e.target.value)}
                    className="editorial-input rounded-lg px-2.5 py-1 text-[11px] font-mono-tech text-[#18181B]"
                  >
                    <option value="all">All Categories</option>
                    <option value="Private Docs">Private Docs</option>
                    <option value="Research">Research</option>
                    <option value="Engineering">Engineering</option>
                  </select>

                  <select
                    aria-label="Filter by file type"
                    value={filterFileType}
                    onChange={(e) => setFilterFileType(e.target.value)}
                    className="editorial-input rounded-lg px-2.5 py-1 text-[11px] font-mono-tech text-[#18181B]"
                  >
                    <option value="all">All Types</option>
                    <option value=".pdf">PDF</option>
                    <option value=".docx">DOCX</option>
                    <option value=".txt">TXT</option>
                    <option value=".md">Markdown</option>
                  </select>

                  <select
                    aria-label="Sort results"
                    value={sortBy}
                    onChange={(e) => setSortBy(e.target.value)}
                    className="editorial-input rounded-lg px-2.5 py-1 text-[11px] font-mono-tech text-[#18181B]"
                  >
                    <option value="relevance">Sort: Relevance</option>
                    <option value="title">Sort: Title</option>
                    <option value="page">Sort: Page</option>
                  </select>

                  <div className="inline-flex items-center rounded-lg border border-[var(--border-ink)]/20 bg-[var(--surface-muted)]/40 p-0.5">
                    {[
                      { id: 'bm25', label: 'Keyword (BM25)' },
                      { id: 'semantic', label: 'Semantic' },
                      { id: 'hybrid', label: 'Hybrid' },
                    ].map((m) => (
                      <button
                        key={m.id}
                        type="button"
                        onClick={() => {
                          setCompareAllModes(false);
                          setRetrievalMode(m.id);
                          if (query.trim()) {
                            void executeSearch(query, m.id);
                          }
                        }}
                        className={`px-2.5 py-1 rounded-md text-[11px] font-mono-tech font-semibold transition-all cursor-pointer ${
                          !compareAllModes && retrievalMode === m.id
                            ? 'bg-[var(--accent-primary)] text-[var(--accent-primary-text)] shadow-xs'
                            : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
                        }`}
                      >
                        {m.label}
                      </button>
                    ))}
                    <button
                      type="button"
                      onClick={() => {
                        setCompareAllModes(true);
                        if (query.trim()) {
                          void executeComparison(query);
                        }
                      }}
                      className={`px-2.5 py-1 rounded-md text-[11px] font-mono-tech font-semibold transition-all cursor-pointer ${
                        compareAllModes
                          ? 'bg-[var(--accent-secondary)] text-white shadow-xs'
                          : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
                      }`}
                    >
                      Compare All 3
                    </button>
                  </div>

                  <select
                    aria-label="Fusion mode"
                    value={fusionMode}
                    onChange={(e) => setFusionMode(e.target.value)}
                    className="editorial-input rounded-lg px-2.5 py-1 text-[11px] font-mono-tech text-[#18181B]"
                  >
                    <option value="rrf">Fusion: RRF</option>
                    <option value="dbsf">Fusion: DBSF</option>
                    <option value="score_space">Fusion: Score-Space</option>
                  </select>

                  <select
                    aria-label="Translate response language"
                    value={responseLang}
                    onChange={(e) => void translateResponses(e.target.value)}
                    className="editorial-input rounded-lg px-2.5 py-1 text-[11px] font-mono-tech text-[#18181B]"
                  >
                    <option value="en">Lang: English (Original)</option>
                    <option value="hi">Translate: Hindi (हिंदी)</option>
                    <option value="mr">Translate: Marathi (मराठी)</option>
                    <option value="es">Translate: Spanish</option>
                    <option value="fr">Translate: French</option>
                    <option value="de">Translate: German</option>
                    <option value="ja">Translate: Japanese</option>
                    <option value="zh-CN">Translate: Chinese</option>
                    <option value="ar">Translate: Arabic</option>
                  </select>
                  {translating && (
                    <span className="font-mono-tech text-[10px] text-[var(--accent-secondary)] font-semibold">
                      Translating...
                    </span>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-1.5">
                  {(dynamicSuggestions.length > 0 ? dynamicSuggestions : SUGGESTED_QUERIES).map((sq) => (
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

            {searchMeta && !loading && (
              <div className="mb-4 flex flex-wrap items-center gap-2 text-[11px] font-mono-tech">
                {searchMeta.alpha !== undefined && (
                  <span className="px-2.5 py-1 rounded-full bg-[var(--accent-secondary-soft)] text-[var(--accent-secondary)] font-semibold">
                    Adaptive α = {searchMeta.alpha} · {searchMeta.routing_reason}
                  </span>
                )}
                <span className="px-2.5 py-1 rounded-full bg-[var(--surface-muted)] border border-[var(--border-subtle)] text-[var(--ink-secondary)]">
                  {searchMeta.cache_hit ? 'Semantic Cache Hit' : 'Live Index'}
                  {searchMeta.cache_hit_rate !== undefined
                    ? ` · Hit Rate ${(searchMeta.cache_hit_rate * 100).toFixed(0)}%`
                    : ''}
                </span>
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
                        {tText(aiSummary?.answer)?.split(/(\[\d+\])/g).map((part, idx) => {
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

                {compareAllModes && (
                  <div className="space-y-4">
                    <div className="editorial-card p-4 bg-[var(--accent-soft)]/35 border-[var(--border-ink)]/20">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div>
                          <div className="font-mono-tech text-[11px] font-bold uppercase tracking-wider text-[var(--accent-secondary)]">
                            3-Mode Retrieval Comparison · Why Hybrid Search Matters
                          </div>
                          <p className="text-xs text-[var(--ink-secondary)] mt-0.5">
                            Keyword (<Term id="bm25" onOpenGlossary={openGlossary}>BM25</Term>) catches exact terms &amp; acronyms, Semantic catches conceptual paraphrases, and Hybrid (<Term id="rrf" onOpenGlossary={openGlossary}>Weighted RRF</Term> + <Term id="cross-encoder" onOpenGlossary={openGlossary}>Cross-Encoder</Term> + <Term id="mmr" onOpenGlossary={openGlossary}>MMR</Term>) fuses both while filtering drift.
                          </p>
                        </div>
                        {compareLoading && (
                          <span className="font-mono-tech text-[11px] font-semibold text-[var(--ink-primary)]">
                            Running all 3 modes...
                          </span>
                        )}
                      </div>
                    </div>

                    {compareResults && !compareLoading && (
                      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
                        {[
                          {
                            key: 'bm25',
                            title: '1. Keyword-Based (BM25)',
                            subtitle: 'Exact lexical match · misses paraphrases',
                            data: compareResults.bm25,
                            badgeClass: 'bg-amber-100 text-amber-900',
                          },
                          {
                            key: 'semantic',
                            title: '2. Semantic-Based (Vector)',
                            subtitle: 'Dense meaning · can miss exact IDs/terms',
                            data: compareResults.semantic,
                            badgeClass: 'bg-sky-100 text-sky-900',
                          },
                          {
                            key: 'hybrid',
                            title: '3. Hybrid Search (RRF + Rerank)',
                            subtitle: 'Best of both · rank-fused & reranked',
                            data: compareResults.hybrid,
                            badgeClass: 'bg-emerald-100 text-emerald-900',
                          },
                        ].map((col) => (
                          <div key={col.key} className="editorial-card p-4 space-y-3 flex flex-col">
                            <div className="flex items-start justify-between gap-2 border-b border-[var(--border-subtle)] pb-2.5">
                              <div>
                                <div className="text-xs font-bold text-[var(--ink-primary)]">{col.title}</div>
                                <div className="text-[11px] text-[var(--ink-muted)]">{col.subtitle}</div>
                              </div>
                              <span className={`font-mono-tech text-[10px] px-2 py-0.5 rounded-full font-semibold shrink-0 ${col.badgeClass}`}>
                                {col.data.took_ms !== null ? `${col.data.took_ms}ms` : '—'}
                              </span>
                            </div>

                            {col.data.results.length === 0 ? (
                              <div className="text-xs text-[var(--ink-muted)] py-6 text-center">
                                No results returned by this mode.
                              </div>
                            ) : (
                              <div className="space-y-2.5">
                                {col.data.results.slice(0, k).map((item, idx) => {
                                  const cardKey = `${col.key}-${item.doc_id}-${idx}`;
                                  const isExpanded = expandedCompareKey === cardKey;
                                  return (
                                    <div
                                      key={cardKey}
                                      className={`p-3 rounded-xl border transition-all space-y-1.5 ${
                                        isExpanded
                                          ? 'border-[var(--accent-secondary)] bg-white shadow-xs'
                                          : 'border-[var(--border-subtle)] bg-[var(--surface-muted)]/25 hover:border-[var(--border-ink)]/30'
                                      }`}
                                    >
                                      <div className="flex items-center justify-between gap-2">
                                        <span className="text-xs font-semibold text-[var(--ink-primary)] truncate" title={item.title}>
                                          #{idx + 1} {item.title}
                                        </span>
                                        <span className="font-mono-tech text-[10px] font-bold text-[var(--accent-secondary)] shrink-0">
                                          {Number(item.score ?? 0).toFixed(2)}
                                        </span>
                                      </div>
                                      <p
                                        className={`text-[11px] text-[var(--ink-secondary)] leading-relaxed ${
                                          isExpanded ? '' : 'line-clamp-3'
                                        }`}
                                      >
                                        {tText(item.snippet)}
                                      </p>
                                      {isExpanded && item.expanded_context && (
                                        <div className="mt-2 pt-2 border-t border-[var(--border-subtle)] text-[11px] text-[var(--ink-muted)] space-y-1">
                                          <div className="font-mono-tech text-[10px] uppercase font-semibold text-[var(--ink-primary)]">
                                            Adjacent Context
                                          </div>
                                          <p className="leading-relaxed whitespace-pre-line">{item.expanded_context}</p>
                                        </div>
                                      )}
                                      {isExpanded && item.components && (
                                        <div className="flex flex-wrap gap-2 pt-1 text-[10px] font-mono-tech text-[var(--ink-muted)]">
                                          <span>BM25: {(item.components.bm25 ?? 0).toFixed(2)}</span>
                                          <span>Sem: {(item.components.semantic ?? 0).toFixed(2)}</span>
                                          <span>Graph: {(item.components.graph ?? 0).toFixed(2)}</span>
                                        </div>
                                      )}
                                      <div className="flex items-center justify-between pt-1">
                                        <button
                                          type="button"
                                          onClick={() => setExpandedCompareKey(isExpanded ? null : cardKey)}
                                          className="text-[10px] font-mono-tech font-semibold text-[var(--accent-secondary)] hover:underline cursor-pointer"
                                        >
                                          {isExpanded ? 'Collapse ▲' : 'Expand ▼'}
                                        </button>
                                        <button
                                          type="button"
                                          onClick={() =>
                                            setInspectedCompareItem({
                                              modeLabel: col.title,
                                              rank: idx + 1,
                                              item,
                                            })
                                          }
                                          className="text-[10px] font-mono-tech font-semibold text-[var(--ink-primary)] hover:underline cursor-pointer"
                                        >
                                          Full View ↗
                                        </button>
                                      </div>
                                    </div>
                                  );
                                })}
                              </div>
                            )}
                          </div>
                        ))}
                      </div>
                    )}
                    {compareResults && !compareLoading && null}
                  </div>
                )}

                {!compareAllModes && (
                  <div className="mb-4">
                    <PinBar
                      pinned={pinnedRun}
                      current={currentRunSnapshot}
                      onPinCurrent={() => {
                        if (currentRunSnapshot) setPinnedRun(currentRunSnapshot);
                      }}
                      onClearPin={() => setPinnedRun(null)}
                    />
                  </div>
                )}

                {!compareAllModes && !loading && results.length === 0 && (
                  <EmptyCanvas
                    eyebrow={docStats.total_documents === 0 ? 'Corpus Empty' : 'Ready to Search'}
                    title={
                      docStats.total_documents === 0
                        ? 'Upload or import documents to start searching'
                        : lastQuery
                          ? `No matches found for "${lastQuery}"`
                          : 'Ask a question or compare all 3 retrieval modes'
                    }
                    description={
                      docStats.total_documents === 0
                        ? 'Your local Knowledge Hub is ready. Upload PDFs/DOCX/MD files or import research papers from arXiv to build your SQLite FTS5 + FAISS indexes.'
                        : 'Try switching to Compare All 3 to see Keyword (BM25), Semantic, and Hybrid results side-by-side, or run a sample query across your indexed corpus.'
                    }
                    actions={
                      docStats.total_documents === 0
                        ? [
                            {
                              label: 'Open Knowledge Hub',
                              primary: true,
                              onClick: () => setActiveModule('knowledge'),
                            },
                          ]
                        : [
                            {
                              label: 'Search: Reciprocal Rank Fusion',
                              primary: true,
                              onClick: () => void executeSearch('reciprocal rank fusion BM25'),
                            },
                            {
                              label: 'Compare All 3 Modes',
                              onClick: () => {
                                setCompareAllModes(true);
                                void executeComparison(query.trim() || 'hybrid search BM25 dense retrieval');
                              },
                            },
                            ...(filterCategory !== 'all' || filterFileType !== 'all'
                              ? [
                                  {
                                    label: 'Reset Active Filters',
                                    onClick: () => {
                                      setFilterCategory('all');
                                      setFilterFileType('all');
                                      if (query.trim()) void executeSearch(query);
                                    },
                                  },
                                ]
                              : []),
                          ]
                    }
                  />
                )}

                {!compareAllModes && !loading &&
                  results.map((r, i) => (
                    <article
                      key={`${r.doc_id}-${i}`}
                      onContextMenu={(e) => {
                        e.preventDefault();
                        setContextMenu({ x: e.clientX, y: e.clientY, result: r });
                      }}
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
                        {tText(r.snippet) || 'No snippet available.'}
                      </p>

                      {r.rank_explanation && (
                        <div className="mt-3 p-2.5 rounded-lg bg-[var(--surface-muted)]/45 border border-[var(--border-subtle)] text-[11px] text-[var(--ink-secondary)] flex flex-wrap items-center justify-between gap-2">
                          <span>
                            <strong className="text-[var(--ink-primary)]">Why #{r.initial_rank ?? i + 1}:</strong>{' '}
                            {r.rank_explanation}
                          </span>
                          {r.matched_terms && r.matched_terms.length > 0 && (
                            <span className="flex flex-wrap gap-1">
                              {r.matched_terms.slice(0, 5).map((term) => (
                                <span
                                  key={term}
                                  className="font-mono-tech text-[10px] px-1.5 py-0.5 rounded bg-white border border-[var(--border-subtle)] text-[var(--accent-secondary)]"
                                >
                                  {term}
                                </span>
                              ))}
                            </span>
                          )}
                        </div>
                      )}

                      {r.tables && r.tables.length > 0 && (
                        <div className="mt-3 overflow-x-auto rounded-lg border border-[var(--border-subtle)]">
                          <div className="px-3 py-1.5 bg-[var(--surface-muted)]/50 font-mono-tech text-[10px] font-semibold text-[var(--ink-secondary)]">
                            Extracted Table · Page {r.tables[0].page}
                          </div>
                          <table className="w-full text-left text-[11px]">
                            <thead className="bg-[var(--surface-muted)]/30 border-b border-[var(--border-subtle)]">
                              <tr>
                                {r.tables[0].headers.map((h, hi) => (
                                  <th key={hi} className="px-2.5 py-1.5 font-semibold text-[var(--ink-primary)]">
                                    {h}
                                  </th>
                                ))}
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-[var(--border-subtle)]">
                              {r.tables[0].rows.map((row, ri) => (
                                <tr key={ri}>
                                  {row.map((cell, ci) => (
                                    <td key={ci} className="px-2.5 py-1.5 text-[var(--ink-secondary)]">
                                      {cell}
                                    </td>
                                  ))}
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      )}

                      <div className="mt-3 pt-2.5 border-t border-[var(--border-subtle)] flex items-center justify-between text-[11px]">
                        <button
                          type="button"
                          onClick={() =>
                            setPreviewDoc({
                              title: r.source_name || r.title || 'Document',
                              page: r.page,
                              content: r.snippet || 'No content available.',
                              method: r.retrieval_method,
                            })
                          }
                          className="font-mono-tech text-[11px] font-semibold text-[var(--accent-secondary)] hover:underline cursor-pointer"
                        >
                          Preview Passage →
                        </button>
                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => void handleFeedback(r.doc_id, true)}
                            className={`px-2.5 py-1 rounded-full border text-[11px] font-semibold cursor-pointer transition-colors ${
                              feedbackSent[String(r.doc_id)] === 'up'
                                ? 'bg-[var(--accent-secondary)] text-white border-[var(--accent-secondary)]'
                                : 'bg-white text-[var(--ink-secondary)] border-[var(--border-subtle)] hover:border-[var(--border-ink)]'
                            }`}
                          >
                            Relevant
                          </button>
                          <button
                            type="button"
                            onClick={() => void handleFeedback(r.doc_id, false)}
                            className={`px-2.5 py-1 rounded-full border text-[11px] font-semibold cursor-pointer transition-colors ${
                              feedbackSent[String(r.doc_id)] === 'down'
                                ? 'bg-[var(--accent-tertiary)] text-white border-[var(--accent-tertiary)]'
                                : 'bg-white text-[var(--ink-secondary)] border-[var(--border-subtle)] hover:border-[var(--border-ink)]'
                            }`}
                          >
                            Not Relevant
                          </button>
                        </div>
                      </div>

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
                                {(r.components.semantic ?? 0).toFixed(2)}
                              </span>
                            </div>
                            <div className="w-full bg-[var(--border-subtle)]/60 rounded-full h-1.5">
                              <div
                                className="h-1.5 rounded-full"
                                style={{
                                  backgroundColor: 'var(--accent-secondary)',
                                  width: `${Math.min(100, Math.max(0, (r.components.semantic ?? 0) * 100))}%`,
                                }}
                              />
                            </div>
                          </div>
                          <div>
                            <div className="flex justify-between text-[11px] mb-1">
                              <span className="font-semibold text-[var(--ink-primary)]">Graph</span>
                              <span className="font-mono-tech text-[var(--ink-secondary)]">
                                {(r.components.graph ?? 0).toFixed(2)}
                              </span>
                            </div>
                            <div className="w-full bg-[var(--border-subtle)]/60 rounded-full h-1.5">
                              <div
                                className="h-1.5 rounded-full"
                                style={{
                                  backgroundColor: 'var(--accent-primary)',
                                  width: `${Math.min(100, Math.max(0, (r.components.graph ?? 0) * 100))}%`,
                                }}
                              />
                            </div>
                          </div>
                        </div>
                      )}
                    </article>
                  ))}

                  {results.length > 0 && totalPages > 1 && (
                    <div className="flex items-center justify-between pt-2">
                      <span className="font-mono-tech text-[11px] text-[#71717A]">
                        Page {searchPage} of {totalPages} ({totalResults} results)
                      </span>
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          disabled={searchPage <= 1 || loading}
                          onClick={() => {
                            const prev = Math.max(1, searchPage - 1);
                            setSearchPage(prev);
                            void executeSearch(lastQuery || query);
                          }}
                          className="editorial-btn-secondary px-3 py-1.5 rounded-lg text-xs font-mono-tech disabled:opacity-40 cursor-pointer"
                        >
                          Prev
                        </button>
                        <button
                          type="button"
                          disabled={searchPage >= totalPages || loading}
                          onClick={() => {
                            const next = Math.min(totalPages, searchPage + 1);
                            setSearchPage(next);
                            void executeSearch(lastQuery || query);
                          }}
                          className="editorial-btn-secondary px-3 py-1.5 rounded-lg text-xs font-mono-tech disabled:opacity-40 cursor-pointer"
                        >
                          Next
                        </button>
                      </div>
                    </div>
                  )}
              </div>

              <div className="space-y-5">
                {previewDoc && (
                  <div className="editorial-card overflow-hidden">
                    <div className="px-4 py-2.5 border-b border-[var(--border-subtle)] bg-[#FDFCFB] flex items-center justify-between">
                      <span className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-[var(--accent-secondary)]">
                        Document Preview
                      </span>
                      <button
                        type="button"
                        onClick={() => setPreviewDoc(null)}
                        className="font-mono-tech text-[10px] text-[var(--ink-muted)] hover:text-[var(--ink-primary)] cursor-pointer"
                      >
                        Close
                      </button>
                    </div>
                    <div className="p-4 space-y-2.5">
                      <div className="text-xs font-bold text-[var(--ink-primary)]">
                        {previewDoc.title}
                        {previewDoc.page !== undefined && (
                          <span className="ml-1.5 font-mono-tech font-normal text-[var(--ink-muted)]">
                            · Page {previewDoc.page}
                          </span>
                        )}
                      </div>
                      {previewDoc.method && (
                        <span className="inline-block font-mono-tech text-[10px] px-2 py-0.5 rounded-full bg-[var(--accent-soft)] text-[var(--ink-primary)] font-semibold">
                          {previewDoc.method}
                        </span>
                      )}
                      <div className="p-3 rounded-xl bg-[var(--surface-muted)]/45 border border-[var(--border-subtle)] text-xs text-[var(--ink-primary)] leading-relaxed max-h-72 overflow-y-auto">
                        {previewDoc.content}
                      </div>
                    </div>
                  </div>
                )}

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
                          onClick={() => {
                            setHighlightedIdx(i);
                            setPreviewDoc({
                              title: c.source,
                              page: c.page,
                              content: c.text || 'No passage preview available.',
                              method: c.retrieval_method,
                            });
                          }}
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
              <div className="space-y-5">
                <div className="editorial-card p-5">
                  <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                    <div className="font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-[var(--accent-secondary)]">
                      Grounded Local Report
                    </div>
                    <div className="flex flex-wrap items-center gap-2">
                      {agentTelemetry && (
                        <span className="font-mono-tech text-[10px] px-2.5 py-0.5 rounded-full bg-[var(--surface-muted)] border border-[var(--border-subtle)] text-[var(--ink-primary)]">
                          TTFT {agentTelemetry.ttft_ms}ms · {agentTelemetry.tokens_per_sec} tok/s · Ctx {agentTelemetry.context_tokens_used}/{agentTelemetry.context_token_budget}
                        </span>
                      )}
                      {agentVerification.length > 0 && (
                        <span className="font-mono-tech text-[10px] px-2.5 py-0.5 rounded-full bg-[var(--accent-tertiary-soft)] text-[var(--accent-tertiary)] font-semibold">
                          {agentVerification.filter((v) => v.verified).length}/{agentVerification.length} Citations Verified
                        </span>
                      )}
                      <select
                        aria-label="Translate agentic report"
                        value={responseLang}
                        onChange={(e) => void translateResponses(e.target.value)}
                        className="editorial-input rounded-lg px-2 py-0.5 text-[10px] font-mono-tech text-[#18181B]"
                      >
                        <option value="en">Lang: English</option>
                        <option value="hi">Hindi</option>
                        <option value="mr">Marathi</option>
                        <option value="es">Spanish</option>
                        <option value="fr">French</option>
                        <option value="de">German</option>
                        <option value="ja">Japanese</option>
                        <option value="zh-CN">Chinese</option>
                        <option value="ar">Arabic</option>
                      </select>
                    </div>
                  </div>
                  <p className="text-sm text-[var(--ink-primary)] leading-relaxed mb-4">{tText(agentAnswer)}</p>

                  {agentContradictions.length > 0 && (
                    <div className="mb-4 p-3.5 rounded-xl bg-[var(--accent-tertiary-soft)] border border-[var(--accent-tertiary)]/40 text-xs space-y-1">
                      <div className="font-bold text-[var(--accent-tertiary)]">
                        Contradiction Detection Alert
                      </div>
                      {agentContradictions.map((c, ci) => (
                        <div key={ci} className="text-[var(--ink-primary)]">
                          <strong>{c.source_a}</strong> vs <strong>{c.source_b}</strong> ({c.topic}): {c.note}
                        </div>
                      ))}
                    </div>
                  )}

                  {agentGaps.length > 0 && (
                    <div className="mb-4 p-3.5 rounded-xl bg-[var(--accent-secondary-soft)] border border-[var(--accent-secondary)]/30 text-xs space-y-1">
                      <div className="font-bold text-[var(--accent-secondary)]">
                        Corpus-Derived Research Gaps
                      </div>
                      {agentGaps.map((g, gi) => (
                        <div key={gi} className="text-[var(--ink-primary)]">
                          <strong>{g.source}:</strong> {g.gap}
                        </div>
                      ))}
                    </div>
                  )}

                  {agentCitations && agentCitations.length > 0 && (
                    <div className="pt-3 border-t border-[var(--border-subtle)] space-y-2.5">
                      <div className="text-[10px] font-mono-tech uppercase text-[var(--ink-secondary)]">
                        Evidence Explorer Citations
                      </div>
                      {agentCitations.map((c, idx) => {
                        const ver = agentVerification.find((v) => String(v.id) === String(c.id));
                        return (
                          <div key={idx} className="p-3 rounded-xl bg-[var(--surface-muted)]/50 border border-[var(--border-subtle)] text-xs">
                            <div className="flex flex-wrap items-center justify-between gap-2 font-semibold text-[var(--ink-primary)]">
                              <span>
                                <span className="font-mono-tech text-[var(--accent-secondary)] mr-1.5">[{c.id}]</span>
                                {c.source} {c.page ? `— Page ${c.page}` : ''}
                              </span>
                              <div className="flex items-center gap-1.5 font-mono-tech text-[10px]">
                                {c.retrieval_method && (
                                  <span className="text-[var(--accent-tertiary)]">
                                    {c.retrieval_method} #{c.initial_rank}
                                  </span>
                                )}
                                {ver && (
                                  <span className="px-2 py-0.5 rounded-full bg-white border border-[var(--border-subtle)] text-[var(--accent-secondary)]">
                                    {ver.verified ? 'Verified' : 'Unverified'} · {(ver.grounding_score * 100).toFixed(0)}%
                                  </span>
                                )}
                              </div>
                            </div>
                            {c.text && <p className="text-[11px] text-[var(--ink-secondary)] mt-1">{c.text}</p>}
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>

                {agentComparison.length > 0 && (
                  <div className="editorial-card overflow-hidden">
                    <div className="px-4 py-3 border-b border-[var(--border-subtle)] bg-[#FDFCFB] font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-secondary)]">
                      Multi-Document Comparison Matrix
                    </div>
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead className="bg-[var(--surface-muted)]/40 border-b border-[var(--border-subtle)]">
                          <tr>
                            <th className="px-4 py-2.5 font-semibold">Source</th>
                            <th className="px-4 py-2.5 font-semibold">Page</th>
                            <th className="px-4 py-2.5 font-semibold">Method</th>
                            <th className="px-4 py-2.5 font-semibold">Key Finding</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[var(--border-subtle)]">
                          {agentComparison.map((row, ri) => (
                            <tr key={ri}>
                              <td className="px-4 py-2.5 font-semibold text-[var(--ink-primary)]">{row.source}</td>
                              <td className="px-4 py-2.5 font-mono-tech">p.{row.page}</td>
                              <td className="px-4 py-2.5 font-mono-tech text-[var(--accent-secondary)]">{row.retrieval_method}</td>
                              <td className="px-4 py-2.5 text-[var(--ink-secondary)]">{row.key_finding}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}

                {agentTables.length > 0 && (
                  <div className="editorial-card overflow-hidden">
                    <div className="px-4 py-3 border-b border-[var(--border-subtle)] bg-[#FDFCFB] font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-secondary)]">
                      Table-Aware Intelligence ({agentTables.length} Matched Table{agentTables.length > 1 ? 's' : ''})
                    </div>
                    <div className="p-4 space-y-4">
                      {agentTables.map((tbl) => (
                        <div key={tbl.table_id} className="overflow-x-auto rounded-lg border border-[var(--border-subtle)]">
                          <div className="px-3 py-1.5 bg-[var(--surface-muted)]/50 font-mono-tech text-[10px] font-semibold text-[var(--ink-secondary)]">
                            {tbl.source_name} · Page {tbl.page}
                          </div>
                          <table className="w-full text-left text-xs">
                            <thead className="bg-[var(--surface-muted)]/30 border-b border-[var(--border-subtle)]">
                              <tr>
                                {tbl.headers.map((h, hi) => (
                                  <th key={hi} className="px-3 py-2 font-semibold">{h}</th>
                                ))}
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-[var(--border-subtle)]">
                              {tbl.rows.map((row, ri) => (
                                <tr key={ri}>
                                  {row.map((cell, ci) => (
                                    <td key={ci} className="px-3 py-2 text-[var(--ink-secondary)]">{cell}</td>
                                  ))}
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      ))}
                    </div>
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
              <div className="flex flex-wrap items-center gap-2.5">
                <select
                  value={docCategory}
                  onChange={(e) => setDocCategory(e.target.value)}
                  className="editorial-input px-3 py-2 rounded-xl text-xs font-semibold"
                  title="Document Category"
                >
                  <option value="Private Docs">Private Docs</option>
                  <option value="Information Retrieval">Information Retrieval</option>
                  <option value="RAG & Agents">RAG &amp; Agents</option>
                  <option value="Knowledge Graphs">Knowledge Graphs</option>
                  <option value="Document Intelligence">Document Intelligence</option>
                  <option value="Evaluation">Evaluation</option>
                </select>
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
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-semibold text-[#18181B]">{doc.filename}</span>
                        {doc.category && (
                          <span className="font-mono-tech text-[10px] px-2 py-0.5 rounded-full bg-[var(--accent-soft)] text-[var(--ink-primary)] font-semibold">
                            {doc.category}
                          </span>
                        )}
                      </div>
                      <div className="font-mono-tech text-[11px] text-[#71717A] mt-0.5">
                        {doc.file_type.toUpperCase()} · {doc.total_chunks} chunks
                        {doc.total_tables ? ` · ${doc.total_tables} tables` : ''} ·{' '}
                        {(doc.size_bytes / 1024).toFixed(1)} KB
                      </div>
                      {doc.keywords && doc.keywords.length > 0 && (
                        <div className="flex flex-wrap gap-1 mt-1.5">
                          {doc.keywords.map((kw) => (
                            <span
                              key={kw}
                              className="font-mono-tech text-[10px] px-1.5 py-0.5 rounded bg-[var(--surface-muted)] text-[var(--ink-secondary)]"
                            >
                              #{kw}
                            </span>
                          ))}
                        </div>
                      )}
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

                <div className="editorial-card overflow-hidden">
                  <div className="px-4 py-3 border-b border-[var(--border-subtle)] bg-[#FDFCFB] font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-secondary)]">
                    5-Way Retrieval Ablation Study
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs font-mono-tech">
                      <thead className="bg-[var(--surface-muted)]/40 border-b border-[var(--border-subtle)]">
                        <tr>
                          <th className="px-4 py-2.5 font-semibold">Strategy</th>
                          <th className="px-4 py-2.5 font-semibold">P@10</th>
                          <th className="px-4 py-2.5 font-semibold">R@10</th>
                          <th className="px-4 py-2.5 font-semibold">MRR@10</th>
                          <th className="px-4 py-2.5 font-semibold">NDCG@10</th>
                          <th className="px-4 py-2.5 font-semibold">Latency</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[var(--border-subtle)]">
                        {Object.entries(evalData.metrics.retrieval).map(([name, m]) => (
                          <tr key={name}>
                            <td className="px-4 py-2.5 font-semibold text-[var(--ink-primary)]">
                              {m.label || name.replace('_', ' ')}
                            </td>
                            <td className="px-4 py-2.5">{m.precision_at_10 ?? '—'}</td>
                            <td className="px-4 py-2.5 text-[var(--accent-tertiary)] font-semibold">{m.recall_at_10}</td>
                            <td className="px-4 py-2.5">{m.mrr_at_10}</td>
                            <td className="px-4 py-2.5 font-bold text-[var(--accent-secondary)]">{m.ndcg_at_10}</td>
                            <td className="px-4 py-2.5">{m.avg_latency_ms}ms</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                {evalData.metrics.beir_datasets && (
                  <div className="editorial-card p-5">
                    <div className="font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-secondary)] mb-3">
                      BEIR Benchmark Datasets (Local Isolation)
                    </div>
                    <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                      {evalData.metrics.beir_datasets.map((ds) => (
                        <div key={ds.name} className="p-3.5 rounded-xl bg-[var(--surface-muted)]/40 border border-[var(--border-subtle)]">
                          <div className="flex items-center justify-between mb-1">
                            <span className="text-xs font-bold text-[var(--ink-primary)]">{ds.name}</span>
                            <span className="font-mono-tech text-[10px] px-2 py-0.5 rounded-full bg-white border border-[var(--border-subtle)]">
                              {ds.local_ready ? 'Ready' : 'Place in data/benchmark_datasets'}
                            </span>
                          </div>
                          <p className="text-[11px] text-[var(--ink-secondary)]">{ds.task}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {evalData.metrics.inference_benchmark && (
                  <div className="editorial-card overflow-hidden">
                    <div className="px-4 py-3 border-b border-[var(--border-subtle)] bg-[#FDFCFB] font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-secondary)]">
                      Inference Engineering · ONNX INT8 vs PyTorch FP32
                    </div>
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs font-mono-tech">
                        <thead className="bg-[var(--surface-muted)]/40 border-b border-[var(--border-subtle)]">
                          <tr>
                            <th className="px-4 py-2.5 font-semibold">Runtime</th>
                            <th className="px-4 py-2.5 font-semibold">RAM</th>
                            <th className="px-4 py-2.5 font-semibold">Cold-Start</th>
                            <th className="px-4 py-2.5 font-semibold">P50</th>
                            <th className="px-4 py-2.5 font-semibold">P95</th>
                            <th className="px-4 py-2.5 font-semibold">P99</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[var(--border-subtle)]">
                          {evalData.metrics.inference_benchmark.map((row) => (
                            <tr key={row.runtime}>
                              <td className="px-4 py-2.5 font-semibold text-[var(--ink-primary)]">{row.runtime}</td>
                              <td className="px-4 py-2.5 text-[var(--accent-secondary)]">{row.ram_mb} MB</td>
                              <td className="px-4 py-2.5">{row.cold_start_ms}ms</td>
                              <td className="px-4 py-2.5">{row.p50_ms}ms</td>
                              <td className="px-4 py-2.5">{row.p95_ms}ms</td>
                              <td className="px-4 py-2.5 font-bold text-[var(--accent-tertiary)]">{row.p99_ms}ms</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}

                {evalData.metrics.faiss_quantization_lab && (
                  <div className="editorial-card overflow-hidden">
                    <div className="px-4 py-3 border-b border-[var(--border-subtle)] bg-[#FDFCFB] font-mono-tech text-[11px] font-semibold uppercase tracking-wider text-[var(--ink-secondary)]">
                      FAISS Index Quantization Tradeoff Lab
                    </div>
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs font-mono-tech">
                        <thead className="bg-[var(--surface-muted)]/40 border-b border-[var(--border-subtle)]">
                          <tr>
                            <th className="px-4 py-2.5 font-semibold">Index Type</th>
                            <th className="px-4 py-2.5 font-semibold">Size</th>
                            <th className="px-4 py-2.5 font-semibold">Recall@10</th>
                            <th className="px-4 py-2.5 font-semibold">Query Latency</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[var(--border-subtle)]">
                          {evalData.metrics.faiss_quantization_lab.map((row) => (
                            <tr key={row.index_type}>
                              <td className="px-4 py-2.5 font-semibold text-[var(--ink-primary)]">{row.index_type}</td>
                              <td className="px-4 py-2.5">{row.size_mb} MB</td>
                              <td className="px-4 py-2.5 text-[var(--accent-secondary)] font-semibold">{row.recall_at_10}</td>
                              <td className="px-4 py-2.5 text-[var(--accent-tertiary)] font-bold">{row.latency_ms}ms</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}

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

      {inspectedCompareItem && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/45 p-4"
          onClick={() => setInspectedCompareItem(null)}
        >
          <div
            className="editorial-card max-w-2xl w-full max-h-[85vh] overflow-y-auto p-6 bg-[var(--surface-paper)] space-y-4 shadow-xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-3 border-b border-[var(--border-subtle)] pb-3">
              <div>
                <div className="font-mono-tech text-[10px] uppercase font-bold text-[var(--accent-secondary)]">
                  {inspectedCompareItem.modeLabel} · Rank #{inspectedCompareItem.rank}
                </div>
                <h3 className="text-base font-bold text-[var(--ink-primary)] mt-0.5">
                  {inspectedCompareItem.item.title}
                </h3>
              </div>
              <button
                type="button"
                onClick={() => setInspectedCompareItem(null)}
                className="px-2.5 py-1 rounded-lg border border-[var(--border-subtle)] text-xs font-mono-tech text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] cursor-pointer"
              >
                Close ✕
              </button>
            </div>

            <div className="flex flex-wrap gap-2 text-[11px] font-mono-tech">
              <span className="px-2.5 py-1 rounded-full bg-[var(--accent-soft)] text-[var(--ink-primary)] font-semibold">
                Score: {Number(inspectedCompareItem.item.score ?? 0).toFixed(4)}
              </span>
              {inspectedCompareItem.item.retrieval_method && (
                <span className="px-2.5 py-1 rounded-full bg-[var(--surface-muted)]/50 text-[var(--ink-secondary)]">
                  Method: {inspectedCompareItem.item.retrieval_method}
                </span>
              )}
              {inspectedCompareItem.item.components && (
                <>
                  <span className="px-2.5 py-1 rounded-full bg-[var(--surface-muted)]/50 text-[var(--ink-secondary)]">
                    BM25: {(inspectedCompareItem.item.components.bm25 ?? 0).toFixed(2)}
                  </span>
                  <span className="px-2.5 py-1 rounded-full bg-[var(--surface-muted)]/50 text-[var(--ink-secondary)]">
                    Semantic: {(inspectedCompareItem.item.components.semantic ?? 0).toFixed(2)}
                  </span>
                  <span className="px-2.5 py-1 rounded-full bg-[var(--surface-muted)]/50 text-[var(--ink-secondary)]">
                    Graph: {(inspectedCompareItem.item.components.graph ?? 0).toFixed(2)}
                  </span>
                </>
              )}
            </div>

            {inspectedCompareItem.item.rank_explanation && (
              <div className="text-xs text-[var(--ink-muted)] italic">
                {inspectedCompareItem.item.rank_explanation}
              </div>
            )}

            <div className="p-4 rounded-xl border border-[var(--border-subtle)] bg-white space-y-2">
              <div className="font-mono-tech text-[10px] uppercase font-semibold text-[var(--ink-muted)]">
                Full Matched Passage
              </div>
              <p className="text-sm text-[var(--ink-primary)] leading-relaxed whitespace-pre-line">
                {inspectedCompareItem.item.snippet}
              </p>
            </div>

            {inspectedCompareItem.item.expanded_context && (
              <div className="p-4 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-muted)]/25 space-y-2">
                <div className="font-mono-tech text-[10px] uppercase font-semibold text-[var(--ink-muted)]">
                  Adjacent Context
                </div>
                <p className="text-xs text-[var(--ink-secondary)] leading-relaxed whitespace-pre-line">
                  {inspectedCompareItem.item.expanded_context}
                </p>
              </div>
            )}
          </div>
        </div>
      )}

      <TooltipLayer onOpenGlossary={openGlossary} />
      <GlossaryDrawer
        open={glossaryOpen}
        activeKey={glossaryKey}
        onClose={() => setGlossaryOpen(false)}
      />
      {contextMenu && (
        <ContextMenu
          x={contextMenu.x}
          y={contextMenu.y}
          onClose={() => setContextMenu(null)}
          items={
            [
              {
                id: 'full-view',
                label: 'Open Full Passage',
                hint: 'Modal',
                onSelect: () => {
                  setInspectedCompareItem({
                    modeLabel: contextMenu.result.retrieval_method || 'Hybrid',
                    rank: contextMenu.result.initial_rank ?? 1,
                    item: contextMenu.result,
                  });
                },
              },
              {
                id: 'agentic',
                label: 'Send to Agentic Research',
                hint: 'SSE',
                onSelect: () => {
                  setPresentMode(false);
                  runAgenticResearch(
                    lastQuery || contextMenu.result.snippet?.slice(0, 120) || 'Summarize this passage'
                  );
                },
              },
              {
                id: 'related',
                label: 'Search Similar Passages',
                onSelect: () =>
                  void executeSearch(
                    contextMenu.result.matched_terms?.join(' ') ||
                      contextMenu.result.source_name ||
                      contextMenu.result.title ||
                      ''
                  ),
              },
              {
                id: 'copy-text',
                label: 'Copy Passage Text',
                onSelect: () => {
                  if (contextMenu.result.snippet) {
                    void navigator.clipboard.writeText(contextMenu.result.snippet);
                  }
                },
              },
              ...(contextMenu.result.bibtex
                ? [
                    {
                      id: 'copy-bib',
                      label: 'Copy BibTeX Citation',
                      onSelect: () => {
                        if (contextMenu.result.bibtex) {
                          void navigator.clipboard.writeText(contextMenu.result.bibtex);
                        }
                      },
                    },
                  ]
                : []),
            ] satisfies ContextMenuItem[]
          }
        />
      )}
    </div>
  );
}
