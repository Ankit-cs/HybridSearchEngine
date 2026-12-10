'use client';

import { useEffect, useLayoutEffect, useRef, useState } from 'react';

export interface ContextMenuItem {
  id: string;
  label: string;
  hint?: string;
  onSelect: () => void;
}

interface ContextMenuProps {
  x: number;
  y: number;
  items: ContextMenuItem[];
  onClose: () => void;
}

export default function ContextMenu({ x, y, items, onClose }: ContextMenuProps) {
  const menuRef = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState<{ left: number; top: number }>({ left: x, top: y });

  useLayoutEffect(() => {
    const el = menuRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const pad = 10;
    const clampedLeft = Math.min(x, window.innerWidth - rect.width - pad);
    const clampedTop = Math.min(y, window.innerHeight - rect.height - pad);
    setPos({
      left: Math.max(pad, clampedLeft),
      top: Math.max(pad, clampedTop),
    });
  }, [x, y, items.length]);

  useEffect(() => {
    const onDown = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        onClose();
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('mousedown', onDown);
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('mousedown', onDown);
      window.removeEventListener('keydown', onKey);
    };
  }, [onClose]);

  return (
    <div
      ref={menuRef}
      role="menu"
      style={{ left: pos.left, top: pos.top }}
      className="fixed z-50 min-w-[210px] py-1.5 rounded-xl border border-[var(--border-ink)] bg-[var(--surface-paper)] shadow-xl"
    >
      {items.map((item) => (
        <button
          key={item.id}
          type="button"
          role="menuitem"
          onClick={() => {
            item.onSelect();
            onClose();
          }}
          className="w-full flex items-center justify-between gap-4 px-3.5 py-2 text-left text-xs text-[var(--ink-primary)] hover:bg-[var(--accent-soft)]/50 cursor-pointer"
        >
          <span className="font-medium">{item.label}</span>
          {item.hint && (
            <span className="font-mono-tech text-[10px] text-[var(--ink-muted)]">{item.hint}</span>
          )}
        </button>
      ))}
    </div>
  );
}
