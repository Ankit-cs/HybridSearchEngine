'use client';

export interface EmptyAction {
  label: string;
  onClick: () => void;
  primary?: boolean;
}

interface EmptyCanvasProps {
  eyebrow?: string;
  title: string;
  description: string;
  actions: EmptyAction[];
}

export default function EmptyCanvas({
  eyebrow = 'No Results Yet',
  title,
  description,
  actions,
}: EmptyCanvasProps) {
  return (
    <div
      className="editorial-card p-6 sm:p-8 text-center space-y-4 bg-[var(--surface-paper)]"
      data-chrome="empty-state"
    >
      <div className="space-y-1.5 max-w-lg mx-auto">
        <div className="font-mono-tech text-[10px] uppercase tracking-wider font-bold text-[var(--accent-secondary)]">
          {eyebrow}
        </div>
        <h3 className="text-base sm:text-lg font-bold text-[var(--ink-primary)]">{title}</h3>
        <p className="text-xs sm:text-sm text-[var(--ink-secondary)] leading-relaxed">{description}</p>
      </div>

      {actions.length > 0 && (
        <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
          {actions.map((act) => (
            <button
              key={act.label}
              type="button"
              onClick={act.onClick}
              className={`px-3.5 py-2 rounded-xl text-xs font-semibold transition-all cursor-pointer ${
                act.primary
                  ? 'bg-[var(--accent-primary)] text-[var(--accent-primary-text)] border border-[var(--border-ink)]/30 shadow-xs'
                  : 'bg-[var(--surface-muted)]/60 text-[var(--ink-primary)] border border-[var(--border-subtle)] hover:border-[var(--border-ink)]/40'
              }`}
            >
              {act.label}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
