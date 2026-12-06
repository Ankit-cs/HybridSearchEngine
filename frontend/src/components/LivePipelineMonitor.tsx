'use client';

import { useState, useEffect, useRef, type ReactNode } from 'react';
import type { ProfileData } from '@/types';

const MAX_HISTORY = 18;

export interface LivePipelineMonitorProps {
  loading: boolean;
  aiLoading: boolean;
  searchTime: number | null;
  aiTime: number | null;
  profileData: ProfileData | null;
  error: string;
  resultCount: number;
  lastQuery: string;
}

interface StageNodeProps {
  title: string;
  subtitle: string;
  msValue: string;
  circleBg: string;
  iconColor: string;
  active: boolean;
  icon: ReactNode;
}

function StageNode({
  title,
  subtitle,
  msValue,
  circleBg,
  iconColor,
  active,
  icon,
}: StageNodeProps) {
  return (
    <div className="flex flex-col items-center text-center min-w-[96px] flex-1">
      <div
        className={`relative w-11 h-11 rounded-full flex items-center justify-center transition-all duration-300 border ${
          active ? 'scale-105 border-[var(--border-ink)] shadow-md' : 'border-[var(--border-ink)]/20'
        }`}
        style={{ backgroundColor: circleBg, color: iconColor }}
      >
        {icon}
        {active && (
          <span
            className="absolute -top-0.5 -right-0.5 w-2.5 h-2.5 rounded-full border-2 border-white animate-ping"
            style={{ backgroundColor: 'var(--accent-secondary)' }}
          />
        )}
      </div>
      <div className="mt-2 text-xs font-bold text-[#18181B] tracking-tight">
        {title}
      </div>
      <div className="mt-0.5 font-mono-tech text-xs font-semibold text-[var(--accent-secondary)] tabular-nums">
        {msValue}ms
      </div>
      <div className="text-[11px] text-[#71717A] leading-tight mt-0.5">
        {subtitle}
      </div>
    </div>
  );
}

function DashedConnector({ active, label }: { active: boolean; label: string }) {
  return (
    <div className="hidden md:flex flex-col items-center justify-center w-14 lg:w-16 shrink-0 -mt-7 relative">
      <span className="font-mono-tech text-[10px] text-[#71717A] mb-1.5">
        {label}
      </span>
      <div className="relative w-full border-t-[1.5px] border-dashed border-[#A1A1AA]">
        {active && (
          <span
            className="absolute -top-[4px] w-2 h-2 rounded-full bg-[#8C3B4A]"
            style={{ animation: 'editorialPulse 850ms linear infinite' }}
          />
        )}
      </div>
    </div>
  );
}

function ActivityBarChart({ history }: { history: number[] }) {
  const slots = 18;
  const padded: Array<number | null> = [
    ...Array(Math.max(0, slots - history.length)).fill(null),
    ...history.slice(-slots),
  ];
  const validValues = history.filter((v) => v > 0);
  const maxVal = validValues.length > 0 ? Math.max(...validValues, 50) : 100;

  return (
    <div className="flex items-end gap-1.5 h-14 px-2 pt-2 border-b border-[#27272A]/25">
      {padded.map((val, idx) => {
        const isPlaceholder = val === null;
        const pct = isPlaceholder
          ? 18 + ((idx * 17) % 35)
          : Math.min(100, Math.max(16, (val / maxVal) * 100));
        const isRecent = !isPlaceholder && idx >= slots - 4;
        return (
          <div
            key={idx}
            className="flex-1 rounded-t-sm transition-all duration-300"
            style={{
              height: `${pct}%`,
              backgroundColor: isPlaceholder
                ? 'var(--bar-placeholder)'
                : isRecent
                ? 'var(--accent-primary)'
                : 'var(--bar-muted)',
              opacity: isPlaceholder ? 0.45 : 1,
            }}
            title={isPlaceholder ? 'No query yet' : `${val.toFixed(1)}ms`}
          />
        );
      })}
    </div>
  );
}

export default function LivePipelineMonitor({
  loading,
  aiLoading,
  searchTime,
  aiTime,
  profileData,
  error,
  resultCount,
  lastQuery,
}: LivePipelineMonitorProps) {
  const [liveMs, setLiveMs] = useState<number>(0);
  const [liveAiMs, setLiveAiMs] = useState<number>(0);
  const [history, setHistory] = useState<number[]>([]);
  const [replaying, setReplaying] = useState<boolean>(false);
  const [collapsed, setCollapsed] = useState<boolean>(false);

  const searchStartRef = useRef<number | null>(null);
  const aiStartRef = useRef<number | null>(null);

  useEffect(() => {
    if (!loading) return;
    searchStartRef.current = performance.now();
    setLiveMs(0);

    let rafId = 0;
    const tick = () => {
      if (searchStartRef.current !== null) {
        setLiveMs(performance.now() - searchStartRef.current);
      }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [loading]);

  useEffect(() => {
    if (!aiLoading) return;
    aiStartRef.current = performance.now();
    setLiveAiMs(0);

    let rafId = 0;
    const tick = () => {
      if (aiStartRef.current !== null) {
        setLiveAiMs(performance.now() - aiStartRef.current);
      }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [aiLoading]);

  useEffect(() => {
    if (!loading && searchTime !== null) {
      setHistory((prev) => [...prev.slice(-(MAX_HISTORY - 1)), searchTime]);
    }
  }, [loading, searchTime]);

  const handleReplay = () => {
    if (loading || aiLoading || replaying) return;
    setReplaying(true);
    setTimeout(() => setReplaying(false), 1600);
  };

  const sortedHistory = [...history].sort((a, b) => a - b);
  const p99Ms =
    sortedHistory.length > 0
      ? sortedHistory[Math.min(sortedHistory.length - 1, Math.floor(sortedHistory.length * 0.99))]
      : null;

  const isSearchActive = loading || replaying;
  const isRagActive = aiLoading || replaying;

  const bm25Val = profileData
    ? (profileData.initial_retrieval_ms ?? 0) +
      (profileData.query_expansion_ms ?? 0) +
      (profileData.dual_embedding_ms ?? 0)
    : searchTime !== null
    ? searchTime * 0.3
    : 0;

  const semVal = profileData
    ? (profileData.semantic_rerank_ms ?? 0) +
      (profileData.ltr_rerank_ms ?? 0) +
      (profileData.agent_memory_ms ?? 0)
    : searchTime !== null
    ? searchTime * 0.55
    : 0;

  return (
    <section className="mb-7">
      <div className="flex flex-wrap items-end justify-between gap-2 pb-2 mb-3 border-b border-[#27272A]/20">
        <div>
          <div className="font-mono-tech text-[10px] font-semibold uppercase tracking-[0.14em] text-[#52525B]">
            01 / Live Pipeline Telemetry
          </div>
          <div className="flex items-baseline gap-2.5 mt-0.5">
            <h2 className="text-lg font-extrabold tracking-tight text-[#18181B]">
              Execution insights
            </h2>
            <span className="font-serif-editorial italic text-base text-[#52525B]">
              {loading
                ? 'Retrieving locally...'
                : aiLoading
                ? 'Synthesizing offline...'
                : 'Measured per stage'}
            </span>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={handleReplay}
            disabled={loading || aiLoading || replaying}
            className="editorial-pill px-3 py-1 rounded-full text-[11px] font-medium cursor-pointer disabled:opacity-40"
          >
            {replaying ? 'Flowing...' : 'Replay flow'}
          </button>
          <button
            type="button"
            onClick={() => setCollapsed((c) => !c)}
            className="editorial-pill px-3 py-1 rounded-full text-[11px] font-medium cursor-pointer"
          >
            {collapsed ? 'Expand' : 'Minimize'}
          </button>
        </div>
      </div>

      {!collapsed && (
        <div className="editorial-card overflow-hidden">
          <div className="flex items-center justify-between px-4 py-2 border-b border-[#27272A]/15 bg-[#FDFCFB]">
            <div className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-[#D6D0CC]" />
              <span className="w-2.5 h-2.5 rounded-full bg-[#D6D0CC]" />
              <span className="w-2.5 h-2.5 rounded-full bg-[#D6D0CC]" />
            </div>
            <div className="flex items-center gap-3">
              {lastQuery && (
                <span className="hidden sm:inline font-mono-tech text-[11px] text-[#71717A] truncate max-w-[220px]">
                  q=&quot;{lastQuery}&quot;
                </span>
              )}
              <span className="text-xs font-semibold text-[#18181B]">
                Pipeline activity
              </span>
            </div>
          </div>

          <div className="px-4 sm:px-5 py-5 bg-[#FFFFFF]">
            <div className="grid grid-cols-2 md:flex md:flex-row items-center justify-between gap-4 md:gap-1">
              <StageNode
                title="Client"
                subtitle={error ? 'Request failed' : `${resultCount} docs`}
                msValue={
                  loading
                    ? liveMs.toFixed(0)
                    : searchTime !== null
                    ? searchTime.toFixed(1)
                    : '0.0'
                }
                circleBg="var(--accent-tertiary-soft)"
                iconColor="var(--accent-tertiary)"
                active={isSearchActive}
                icon={
                  <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.75" d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z" />
                  </svg>
                }
              />

              <DashedConnector active={isSearchActive} label="query" />

              <StageNode
                title="BM25 + Expand"
                subtitle={
                  profileData?.initial_retrieval_ms !== undefined
                    ? `init ${profileData.initial_retrieval_ms}ms`
                    : 'Lexical index'
                }
                msValue={
                  loading
                    ? (liveMs * 0.35).toFixed(0)
                    : searchTime !== null
                    ? bm25Val.toFixed(1)
                    : '0.0'
                }
                circleBg="var(--accent-secondary-soft)"
                iconColor="var(--accent-secondary)"
                active={isSearchActive}
                icon={
                  <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.75" d="M4 6h16M4 12h10M4 18h14" />
                  </svg>
                }
              />

              <DashedConnector active={isSearchActive} label="RRF" />

              <StageNode
                title="Semantic + LTR"
                subtitle={
                  profileData?.ltr_rerank_ms !== undefined
                    ? `ltr ${profileData.ltr_rerank_ms}ms`
                    : 'Vector + ranker'
                }
                msValue={
                  loading
                    ? (liveMs * 0.55).toFixed(0)
                    : searchTime !== null
                    ? semVal.toFixed(1)
                    : '0.0'
                }
                circleBg="var(--surface-muted)"
                iconColor="var(--ink-primary)"
                active={isSearchActive}
                icon={
                  <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.75" d="M5 13l4 4L19 7" />
                  </svg>
                }
              />

              <DashedConnector active={isRagActive} label="local" />

              <StageNode
                title="Local Synthesis"
                subtitle={aiLoading ? 'Extracting...' : aiTime !== null ? 'Grounded' : 'Standby'}
                msValue={
                  aiLoading
                    ? liveAiMs.toFixed(0)
                    : aiTime !== null
                    ? aiTime.toFixed(0)
                    : '0'
                }
                circleBg="var(--accent-soft)"
                iconColor="var(--ink-primary)"
                active={isRagActive}
                icon={
                  <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.75" d="M13 10V3L4 14h7v7l9-11h-7z" />
                  </svg>
                }
              />
            </div>

            <div className="mt-5 pt-3 border-t border-[#DED7D2]">
              <div className="flex items-center justify-between mb-1">
                <span className="font-mono-tech text-[10px] font-semibold uppercase tracking-[0.12em] text-[#52525B]">
                  Latency History (ms)
                </span>
                <span className="font-mono-tech text-xs font-semibold text-[#18181B]">
                  Live clock:{' '}
                  <span className="text-[var(--accent-secondary)]">
                    {loading
                      ? `${liveMs.toFixed(0)}ms`
                      : searchTime !== null
                      ? `${searchTime.toFixed(2)}ms`
                      : '0.00ms'}
                  </span>
                </span>
              </div>
              <ActivityBarChart history={history} />
            </div>

            <div className="mt-3.5 flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                <span className="font-mono-tech text-[10px] font-semibold uppercase tracking-[0.12em] text-[#52525B] mr-1">
                  Recorded Stages
                </span>
                <span className="editorial-pill px-2.5 py-0.5 rounded-full font-medium">Query</span>
                <span className="text-[#71717A]">→</span>
                <span className="editorial-pill px-2.5 py-0.5 rounded-full font-medium">BM25</span>
                <span className="text-[#71717A]">→</span>
                <span className="editorial-pill px-2.5 py-0.5 rounded-full font-medium">Semantic</span>
                <span className="text-[#71717A]">→</span>
                <span className="editorial-pill px-2.5 py-0.5 rounded-full font-medium">Local RAG</span>
              </div>

              <div className="flex items-center gap-4 font-mono-tech text-xs text-[#52525B]">
                <span>
                  p99:{' '}
                  <strong className="text-[#18181B]">
                    {p99Ms !== null ? `${p99Ms.toFixed(1)}ms` : '—'}
                  </strong>
                </span>
                <span>
                  Queries: <strong className="text-[#18181B]">{history.length}</strong>
                </span>
              </div>
            </div>
          </div>
        </div>
      )}

      <style jsx>{`
        @keyframes editorialPulse {
          0% { left: 0%; opacity: 0; }
          20% { opacity: 1; }
          80% { opacity: 1; }
          100% { left: calc(100% - 8px); opacity: 0; }
        }
      `}</style>
    </section>
  );
}
