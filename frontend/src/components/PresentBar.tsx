'use client';

import { useEffect } from 'react';

interface PresentBarProps {
  active: boolean;
  activeModule: string;
  query: string;
  docCount: number;
  onExit: () => void;
}

export default function PresentBar({
  active,
  activeModule,
  query,
  docCount,
  onExit,
}: PresentBarProps) {
  useEffect(() => {
    if (!active) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onExit();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [active, onExit]);

  if (!active) return null;

  return (
    <div
      className="sticky top-0 z-40 flex flex-wrap items-center justify-between gap-3 px-5 py-2.5 border-b border-[var(--border-ink)] bg-[var(--surface-paper)]/95 backdrop-blur-sm shadow-xs"
      role="region"
      aria-label="Presentation mode bar"
    >
      <div className="flex items-center gap-3">
        <span className="font-mono-tech text-[10px] uppercase font-bold px-2.5 py-0.5 rounded-full bg-[var(--accent-primary)] text-[var(--accent-primary-text)]">
          Presentation Mode
        </span>
        <span className="text-xs font-bold text-[var(--ink-primary)]">
          Docudex · {activeModule.toUpperCase()}
        </span>
        {query && (
          <span className="hidden sm:inline font-mono-tech text-[11px] text-[var(--ink-secondary)] truncate max-w-md">
            Query: &ldquo;{query}&rdquo;
          </span>
        )}
      </div>

      <div className="flex items-center gap-3">
        <span className="font-mono-tech text-[11px] text-[var(--ink-muted)]">
          Corpus: <strong className="text-[var(--ink-primary)]">{docCount}</strong> docs · 100% Offline
        </span>
        <button
          type="button"
          onClick={onExit}
          className="px-3 py-1 rounded-lg border border-[var(--border-ink)]/30 bg-[var(--surface-muted)]/60 text-xs font-mono-tech font-semibold text-[var(--ink-primary)] hover:bg-[var(--accent-soft)] cursor-pointer"
        >
          Exit Presentation (Esc)
        </button>
      </div>
    </div>
  );
}
