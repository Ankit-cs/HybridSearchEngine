import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const CSS_PATH = join(__dirname, 'app', 'globals.css');

function parseThemeTokens(css, selectorPattern) {
  const match = css.match(selectorPattern);
  assert.ok(match, `Could not find CSS block matching ${selectorPattern}`);
  const tokens = {};
  for (const line of match[1].split('\n')) {
    const m = line.match(/^\s*(--[a-z0-9-]+)\s*:\s*([^;]+);/i);
    if (m) tokens[m[1]] = m[2].trim();
  }
  return tokens;
}

function hexToRgb(hex) {
  const clean = hex.replace('#', '').trim();
  assert.equal(clean.length, 6, `Expected 6-digit hex color, got: ${hex}`);
  return [
    parseInt(clean.slice(0, 2), 16),
    parseInt(clean.slice(2, 4), 16),
    parseInt(clean.slice(4, 6), 16),
  ];
}

function relativeLuminance([r, g, b]) {
  const [rs, gs, bs] = [r, g, b].map((v) => {
    const s = v / 255;
    return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  });
  return 0.2126 * rs + 0.7152 * gs + 0.0722 * bs;
}

function contrastRatio(hexA, hexB) {
  const l1 = relativeLuminance(hexToRgb(hexA));
  const l2 = relativeLuminance(hexToRgb(hexB));
  const [hi, lo] = l1 >= l2 ? [l1, l2] : [l2, l1];
  return (hi + 0.05) / (lo + 0.05);
}

const css = readFileSync(CSS_PATH, 'utf-8');
const themes = {
  blush: parseThemeTokens(css, /\[data-theme="blush"\]\s*\{([\s\S]*?)\}/),
  transit: parseThemeTokens(css, /\[data-theme="transit"\]\s*\{([\s\S]*?)\}/),
};

for (const [name, t] of Object.entries(themes)) {
  test(`${name} theme passes WCAG AA contrast checks`, () => {
    const pairs = [
      ['ink-primary on surface-paper', t['--ink-primary'], t['--surface-paper'], 4.5],
      ['ink-secondary on surface-paper', t['--ink-secondary'], t['--surface-paper'], 4.5],
      ['ink-muted on surface-paper', t['--ink-muted'], t['--surface-paper'], 4.5],
      ['ink-primary on bg-canvas', t['--ink-primary'], t['--bg-canvas'], 4.5],
      ['ink-primary on accent-soft', t['--ink-primary'], t['--accent-soft'], 4.5],
      ['accent-primary-text on accent-primary', t['--accent-primary-text'], t['--accent-primary'], 4.5],
      ['accent-secondary on surface-paper', t['--accent-secondary'], t['--surface-paper'], 4.5],
      ['accent-tertiary on surface-paper', t['--accent-tertiary'], t['--surface-paper'], 3.0],
    ];

    for (const [label, fg, bg, minRatio] of pairs) {
      const r = contrastRatio(fg, bg);
      assert.ok(
        r >= minRatio,
        `[${name}] ${label} (${fg} on ${bg}) contrast ${r.toFixed(2)} < ${minRatio}`
      );
    }
  });
}
