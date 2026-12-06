'use client';

import { useEffect, useState, type CSSProperties } from 'react';

export type ThemeId = 'blush' | 'transit';

const THEMES: Array<{
  id: ThemeId;
  label: string;
  shortLabel: string;
  dotColor: string;
  bgPreview: string;
}> = [
  {
    id: 'blush',
    label: 'Blush Editorial',
    shortLabel: 'Blush',
    dotColor: '#8c3b4a',
    bgPreview: '#f3dce0',
  },
  {
    id: 'transit',
    label: 'Transit Signal',
    shortLabel: 'Transit',
    dotColor: '#facc15',
    bgPreview: '#fef9c3',
  },
];

export default function ThemeSwitcher() {
  const [theme, setTheme] = useState<ThemeId>('blush');

  useEffect(() => {
    const saved = window.localStorage.getItem('docudex_theme') as ThemeId | null;
    const initial: ThemeId = saved === 'blush' || saved === 'transit' ? saved : 'blush';
    setTheme(initial);
    document.documentElement.setAttribute('data-theme', initial);
  }, []);

  const selectTheme = (next: ThemeId) => {
    setTheme(next);
    document.documentElement.setAttribute('data-theme', next);
    window.localStorage.setItem('docudex_theme', next);
  };

  const activeTheme = THEMES.find((t) => t.id === theme) ?? THEMES[0];

  return (
    <div
      className="inline-flex items-center gap-2.5 px-3 py-1.5 rounded-full border border-[var(--border-ink)] shadow-sm"
      style={{ backgroundColor: 'var(--surface-paper)' }}
    >
      <span className="font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-[var(--ink-secondary)]">
        Theme
      </span>
      <div className="flex items-center gap-2">
        {THEMES.map((t) => (
          <button
            key={t.id}
            type="button"
            onClick={() => selectTheme(t.id)}
            data-active={theme === t.id}
            className="theme-dot-btn"
            style={
              {
                backgroundColor: t.bgPreview,
                '--dot-fill': t.dotColor,
              } as CSSProperties
            }
            title={`Switch to ${t.label}`}
            aria-label={`Switch to ${t.label}`}
          />
        ))}
      </div>
      <span className="hidden sm:inline font-mono-tech text-[10px] font-semibold text-[var(--ink-primary)]">
        {activeTheme.shortLabel}
      </span>
    </div>
  );
}
