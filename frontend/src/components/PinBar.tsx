'use client';

export interface PinnedSearchRun {
  label: string;
  query: string;
  mode: string;
  fusion: string;
  latencyMs: number | null;
  resultCount: number;
  topScore: number;
}

interface PinBarProps {
  pinned: PinnedSearchRun | null;
  current: PinnedSearchRun | null;
  onPinCurrent: () => void;
  onClearPin: () => void;
}

type DeltaTone = 'better' | 'worse' | 'same';

function compareMetric(
  thenVal: number | null,
  nowVal: number | null,
  lowerIsBetter: boolean,
  threshold: number,
  suffix = ''
): { text: string; tone: DeltaTone } {
  if (thenVal === null || nowVal === null) {
    return { text: '—', tone: 'same' };
  }
  const diff = nowVal - thenVal;
  if (Math.abs(diff) <= threshold) {
    return { text: `${thenVal}${suffix} → ${nowVal}${suffix}`, tone: 'same' };
  }
  const improved = lowerIsBetter ? diff < 0 : diff > 0;
  return {
    text: `${thenVal}${suffix} → ${nowVal}${suffix}`,
    tone: improved ? 'better' : 'worse',
  };
}

const TONE_CLASSES: Record<DeltaTone, string> = {
  better: 'bg-[var(--accent-tertiary-soft)] text-[var(--accent-tertiary)] border-[var(--accent-tertiary)]/30',
  worse: 'bg-[var(--accent-soft)] text-[var(--accent-primary)] border-[var(--accent-primary)]/30',
  same: 'bg-[var(--surface-muted)]/60 text-[var(--ink-secondary)] border-[var(--border-subtle)]',
};

export default function PinBar({ pinned, current, onPinCurrent, onClearPin }: PinBarProps) {
  if (!pinned && !current) return null;

  if (!pinned && current) {
    return (
      <div className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-paper)] text-xs">
        <span className="font-mono-tech text-[11px] text-[var(--ink-secondary)]">
          Pin this run as a baseline to compare <strong className="text-[var(--ink-primary)]">then → now</strong> deltas across modes or filters.
        </span>
        <button
          type="button"
          onClick={onPinCurrent}
          className="px-2.5 py-1 rounded-lg bg-[var(--accent-soft)] text-[var(--ink-primary)] border border-[var(--border-ink)]/20 font-mono-tech text-[11px] font-semibold hover:opacity-90 cursor-pointer"
        >
          Pin Baseline
        </button>
      </div>
    );
  }

  if (!pinned) return null;

  const latCmp = compareMetric(
    pinned.latencyMs !== null ? Math.round(pinned.latencyMs) : null,
    current?.latencyMs !== null && current?.latencyMs !== undefined ? Math.round(current.latencyMs) : null,
    true,
    5,
    'ms'
  );
  const scoreCmp = compareMetric(
    Number(pinned.topScore.toFixed(2)),
    current ? Number(current.topScore.toFixed(2)) : null,
    false,
    0.02
  );
  const countCmp = compareMetric(
    pinned.resultCount,
    current ? current.resultCount : null,
    false,
    0
  );

  return (
    <div
      className="flex flex-wrap items-center justify-between gap-2.5 px-3.5 py-2.5 rounded-xl border border-[var(--border-ink)]/30 bg-[var(--surface-paper)] shadow-xs text-xs"
      role="region"
      aria-label="Pinned baseline comparison"
    >
      <div className="flex flex-wrap items-center gap-2">
        <span className="font-mono-tech text-[10px] uppercase font-bold px-2 py-0.5 rounded-full bg-[var(--accent-primary)] text-[var(--accent-primary-text)]">
          Pinned: {pinned.mode.toUpperCase()} / {pinned.fusion.toUpperCase()}
        </span>
        {current && (
          <>
            <span className={`font-mono-tech text-[11px] px-2 py-0.5 rounded-md border ${TONE_CLASSES[latCmp.tone]}`}>
              Latency: {latCmp.text}
            </span>
            <span className={`font-mono-tech text-[11px] px-2 py-0.5 rounded-md border ${TONE_CLASSES[scoreCmp.tone]}`}>
              Top Score: {scoreCmp.text}
            </span>
            <span className={`font-mono-tech text-[11px] px-2 py-0.5 rounded-md border ${TONE_CLASSES[countCmp.tone]}`}>
              Hits: {countCmp.text}
            </span>
          </>
        )}
      </div>

      <div className="flex items-center gap-2">
        {current && (
          <button
            type="button"
            onClick={onPinCurrent}
            className="font-mono-tech text-[11px] font-semibold text-[var(--accent-secondary)] hover:underline cursor-pointer"
          >
            Update Pin
          </button>
        )}
        <button
          type="button"
          onClick={onClearPin}
          className="font-mono-tech text-[11px] font-semibold text-[var(--ink-muted)] hover:text-[var(--ink-primary)] cursor-pointer"
        >
          Unpin ✕
        </button>
      </div>
    </div>
  );
}
