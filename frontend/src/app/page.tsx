'use client';

import { useState } from 'react';
import Link from 'next/link';
import ThemeSwitcher from '@/components/ThemeSwitcher';

const PREVIEW_SCENARIOS = [
  {
    id: 'hybrid',
    tab: 'Hybrid Retrieval',
    query: 'What are the limitations of purely semantic vector retrieval?',
    corpusLabel: '24 private documents · 418 indexed chunks',
    finding:
      'Purely dense vector retrieval struggles with exact identifiers, acronyms, and rare technical terms. Docudex fuses BM25 lexical matching with semantic signals and Evidence Grading for verified, page-grounded answers.',
    latency: '18.4ms',
    mrr: '0.842',
    sources: [
      { doc: 'Architecture_Spec.pdf', page: 8, method: 'Both', rank: 1 },
      { doc: 'Retrieval_Benchmark_Notes.md', page: 15, method: 'BM25', rank: 2 },
    ],
    hubDocs: [
      { name: 'Architecture_Spec.pdf', chunks: 184, extraction: 'Hybrid OCR', section: 'Methodology' },
      { name: 'Retrieval_Benchmark_Notes.md', chunks: 96, extraction: 'Native', section: 'Evaluation' },
      { name: 'CrossEncoder_Latency_Study.pdf', chunks: 138, extraction: 'Native', section: 'Results' },
    ],
    agenticStages: ['Query Analyzer', 'Sub-Questions (2)', 'Weighted RRF', '700ms Cross-Encoder', 'PRF Grader', '<source> Guard'],
    graphTopNodes: [
      { name: 'Architecture_Spec.pdf', pagerank: 0.94, kind: 'document' },
      { name: 'reciprocal_rank_fusion', pagerank: 0.87, kind: 'concept' },
      { name: 'cross_encoder', pagerank: 0.81, kind: 'concept' },
    ],
    evalMetrics: { ndcg: '0.876', judged: '0.940', ci: '+0.12 ± 0.03', cacheHit: '68%' },
  },
  {
    id: 'compliance',
    tab: 'Policy & Compliance',
    query: 'What is the reimbursement policy for international travel?',
    corpusLabel: '14 HR & Finance policies · 192 indexed chunks',
    finding:
      'International travel requires pre-approval from a department lead 14 days prior. Economy airfare and itemized lodging receipts up to policy caps are reimbursed within 10 business days.',
    latency: '14.2ms',
    mrr: '0.891',
    sources: [
      { doc: 'Employee_Handbook_2026.pdf', page: 22, method: 'Semantic', rank: 1 },
      { doc: 'Travel_Expense_SOP.docx', page: 4, method: 'Both', rank: 2 },
    ],
    hubDocs: [
      { name: 'Employee_Handbook_2026.pdf', chunks: 112, extraction: 'Native', section: 'Policy' },
      { name: 'Travel_Expense_SOP.docx', chunks: 48, extraction: 'Native', section: 'Compliance' },
      { name: 'Receipt_Audit_Scan.pdf', chunks: 32, extraction: 'OCR:RapidOCR', section: 'Appendix' },
    ],
    agenticStages: ['Query Analyzer', 'Policy Scope (kb_id)', 'SQLite FTS5 + FAISS', 'Topic Alignment', 'AnswerCard', 'Citation Check'],
    graphTopNodes: [
      { name: 'Employee_Handbook_2026.pdf', pagerank: 0.96, kind: 'document' },
      { name: 'reimbursement', pagerank: 0.89, kind: 'concept' },
      { name: 'pre_approval', pagerank: 0.78, kind: 'concept' },
    ],
    evalMetrics: { ndcg: '0.904', judged: '0.965', ci: '+0.15 ± 0.02', cacheHit: '74%' },
  },
  {
    id: 'engineering',
    tab: 'Engineering Docs',
    query: 'Where is JWT validation implemented and how are expired tokens handled?',
    corpusLabel: '19 API & security manuals · 310 indexed chunks',
    finding:
      'JWT signature verification runs in the API gateway middleware before route dispatch. Expired tokens return HTTP 401 with a refresh-token challenge rather than falling back to cached sessions.',
    latency: '11.9ms',
    mrr: '0.914',
    sources: [
      { doc: 'Auth_Gateway_Design.md', page: 3, method: 'BM25', rank: 1 },
      { doc: 'Security_Audit_Report.pdf', page: 11, method: 'Both', rank: 2 },
    ],
    hubDocs: [
      { name: 'Auth_Gateway_Design.md', chunks: 140, extraction: 'Native', section: 'Architecture' },
      { name: 'Security_Audit_Report.pdf', chunks: 105, extraction: 'Native', section: 'Findings' },
      { name: 'Token_Rotation_Runbook.md', chunks: 65, extraction: 'Native', section: 'Operations' },
    ],
    agenticStages: ['Query Analyzer', 'Boolean AST Filter', 'HNSW-SQ8 + FTS5', 'Proper-Case Rerank', 'Citation Bounds', 'Grounded Synthesis'],
    graphTopNodes: [
      { name: 'Auth_Gateway_Design.md', pagerank: 0.95, kind: 'document' },
      { name: 'jwt_validation', pagerank: 0.91, kind: 'concept' },
      { name: 'refresh_token', pagerank: 0.83, kind: 'concept' },
    ],
    evalMetrics: { ndcg: '0.918', judged: '0.972', ci: '+0.17 ± 0.02', cacheHit: '81%' },
  },
];

const OVERVIEW_FEATURES = [
  { id: 'hub', label: '01 Knowledge Hub' },
  { id: 'search', label: '02 Hybrid Search' },
  { id: 'agentic', label: '03 Agentic Research' },
  { id: 'graph', label: '04 Knowledge Graph' },
  { id: 'eval', label: '05 Evaluation' },
] as const;

type OverviewFeatureId = (typeof OVERVIEW_FEATURES)[number]['id'];

const PIPELINE_STEPS = [
  { title: 'Upload Documents', sub: 'PDF, DOCX, TXT, MD' },
  { title: 'Index & Process', sub: 'Chunk · Embed' },
  { title: 'Hybrid Retrieval', sub: 'BM25 + Semantic' },
  { title: 'Agentic Research', sub: 'Analyze · Reason · Verify' },
  { title: 'Get Trusted Answers', sub: 'With Citations' },
];

const RAGAS_BARS = [
  { label: 'Faithfulness', hybrid: 91, vector: 74, bm25: 68 },
  { label: 'Answer Relevancy', hybrid: 93, vector: 78, bm25: 71 },
  { label: 'Context Precision', hybrid: 88, vector: 70, bm25: 65 },
  { label: 'Context Recall', hybrid: 86, vector: 72, bm25: 64 },
];

type FooterModalType = 'privacy' | 'terms' | 'support' | null;

export default function LandingPage() {
  const [selectedIdx, setSelectedIdx] = useState<number>(0);
  const [selectedFeature, setSelectedFeature] = useState<OverviewFeatureId>('search');
  const [footerModal, setFooterModal] = useState<FooterModalType>(null);
  const scenario = PREVIEW_SCENARIOS[selectedIdx];

  return (
    <div className="min-h-screen text-[var(--ink-primary)] relative overflow-x-hidden">
      {/* Atmospheric Theme-Matched Flowing Waves & Glowing Orbs Backdrop */}
      <div
        aria-hidden="true"
        className="pointer-events-none fixed inset-0 -z-10 overflow-hidden"
      >
        {/* Top-left & top-right ambient glows */}
        <div
          className="absolute -top-32 -left-24 w-[520px] h-[520px] rounded-full blur-3xl opacity-55"
          style={{ backgroundColor: 'var(--accent-soft)' }}
        />
        <div
          className="absolute top-12 -right-28 w-[560px] h-[560px] rounded-full blur-3xl opacity-45"
          style={{ backgroundColor: 'var(--accent-secondary-soft)' }}
        />
        <div
          className="absolute bottom-[-140px] left-1/3 w-[600px] h-[420px] rounded-full blur-3xl opacity-40"
          style={{ backgroundColor: 'var(--accent-tertiary-soft)' }}
        />

        {/* Sweeping organic wave ribbons */}
        <svg
          viewBox="0 0 1440 900"
          fill="none"
          xmlns="http://www.w3.org/2000/svg"
          preserveAspectRatio="xMidYMid slice"
          className="w-full h-full opacity-65"
        >
          <path
            d="M-120 340 C 260 210, 580 460, 960 320 C 1220 225, 1380 280, 1560 210 L 1560 440 C 1320 510, 1080 430, 820 510 C 480 615, 180 450, -120 530 Z"
            fill="var(--accent-soft)"
            fillOpacity="0.45"
          />
          <path
            d="M-80 120 C 320 40, 640 220, 1040 120 C 1260 65, 1400 110, 1540 70"
            stroke="var(--accent-secondary)"
            strokeOpacity="0.12"
            strokeWidth="1.5"
          />
          <path
            d="M-80 620 C 280 540, 620 740, 1020 620 C 1240 555, 1390 610, 1540 560"
            stroke="var(--accent-tertiary)"
            strokeOpacity="0.16"
            strokeWidth="2"
            strokeDasharray="4 8"
          />
          <circle
            cx="1240"
            cy="220"
            r="140"
            fill="var(--accent-secondary-soft)"
            fillOpacity="0.5"
          />
        </svg>
      </div>

      {/* Minimal Top Navbar */}
      <nav
        className="sticky top-0 z-30 border-b border-[var(--border-ink)]/10 backdrop-blur-md"
        style={{ backgroundColor: 'var(--bg-sidebar)' }}
      >
        <div className="max-w-6xl mx-auto px-3 sm:px-6 h-16 flex items-center justify-between gap-2 sm:gap-4">
          <Link href="/" className="flex items-center gap-2.5">
            <div
              className="w-8 h-8 rounded-lg border border-[var(--border-ink)]/25 flex items-center justify-center font-extrabold text-sm shadow-xs"
              style={{
                backgroundColor: 'var(--accent-soft)',
                color: 'var(--accent-secondary)',
              }}
            >
              D
            </div>
            <span className="text-base font-bold tracking-tight text-[var(--ink-primary)]">
              Docudex
            </span>
          </Link>

          <div className="hidden md:flex items-center gap-8 text-xs font-medium text-[var(--ink-secondary)]">
            <a href="#workflow" className="hover:text-[var(--ink-primary)] transition-colors">
              How It Works
            </a>
            <a href="#features" className="hover:text-[var(--ink-primary)] transition-colors">
              Features
            </a>
            <a href="#benchmarks" className="hover:text-[var(--ink-primary)] transition-colors">
              Benchmarks
            </a>
          </div>

          <div className="flex items-center gap-2 sm:gap-3">
            <ThemeSwitcher />
            <Link
              href="/app"
              className="px-3 sm:px-4 py-2 rounded-full text-[11px] sm:text-xs font-semibold bg-[var(--accent-primary)] text-[var(--accent-primary-text)] border border-[var(--border-ink)]/25 hover:opacity-90 transition-opacity whitespace-nowrap shadow-xs"
            >
              Launch App →
            </Link>
          </div>
        </div>
      </nav>

      {/* Concept A: Centered Editorial Hero */}
      <section className="max-w-5xl mx-auto px-4 sm:px-6 pt-14 pb-10 text-center">
        <div
          className="inline-flex items-center gap-2 px-3.5 py-1 rounded-full border border-[var(--border-ink)]/15 font-mono-tech text-[10px] font-semibold uppercase tracking-[0.14em] mb-6 shadow-xs"
          style={{
            backgroundColor: 'var(--surface-paper)',
            color: 'var(--ink-secondary)',
          }}
        >
          <span
            className="w-2 h-2 rounded-full"
            style={{ backgroundColor: 'var(--accent-primary)' }}
          />
          Private · Offline · Intelligent
        </div>

        <h1 className="font-serif-editorial text-5xl sm:text-6xl md:text-7xl font-normal tracking-tight text-[var(--ink-primary)] leading-[1.04] max-w-4xl mx-auto">
          Your documents hold answers.{' '}
          <span className="italic text-[var(--accent-secondary)]">Discover them</span> with
          Docudex.
        </h1>

        <p className="mt-5 text-sm sm:text-base text-[var(--ink-secondary)] leading-relaxed max-w-xl mx-auto">
          Search. Understand. Discover. An autonomous, self-correcting research platform that
          connects your private PDFs, manuals, and notes—strictly on your own machine.
        </p>

        <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
          <Link
            href="/app"
            className="px-6 py-3 rounded-full text-xs sm:text-sm font-semibold bg-[var(--ink-primary)] text-white hover:opacity-90 transition-all shadow-sm"
          >
            Explore Docudex →
          </Link>
          <a
            href="#workflow"
            className="px-6 py-3 rounded-full text-xs sm:text-sm font-semibold bg-[var(--surface-paper)] text-[var(--ink-primary)] border border-[var(--border-ink)]/20 hover:border-[var(--border-ink)]/50 transition-all shadow-xs"
          >
            See how it works ▶
          </a>
        </div>
      </section>

      {/* Large Centered Product Showcase Mockup */}
      <section className="max-w-5xl mx-auto px-4 sm:px-6 pb-16">
        <div
          className="rounded-2xl border border-[var(--border-ink)]/15 bg-[var(--surface-paper)] overflow-hidden"
          style={{
            boxShadow: '0 24px 60px -15px rgba(24, 24, 27, 0.12), 0 4px 16px -4px rgba(24, 24, 27, 0.05)',
          }}
        >
          <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3 border-b border-[var(--border-subtle)] bg-[var(--surface-paper)]">
            <div className="flex items-center gap-3">
              <div className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-[#E5E0DC]" />
                <span className="w-2.5 h-2.5 rounded-full bg-[#E5E0DC]" />
                <span className="w-2.5 h-2.5 rounded-full bg-[#E5E0DC]" />
              </div>
              <span className="font-mono-tech text-[11px] font-semibold text-[var(--ink-secondary)]">
                Docudex Overview · Local Workspace
              </span>
            </div>

            <div className="flex flex-wrap gap-1.5">
              {PREVIEW_SCENARIOS.map((sc, idx) => (
                <button
                  key={sc.id}
                  type="button"
                  onClick={() => setSelectedIdx(idx)}
                  className={`px-3 py-1 rounded-full text-[11px] font-semibold transition-all cursor-pointer border ${selectedIdx === idx
                    ? 'bg-[var(--accent-primary)] text-[var(--accent-primary-text)] border-[var(--border-ink)]/30'
                    : 'bg-[var(--surface-muted)]/40 text-[var(--ink-secondary)] border-transparent hover:border-[var(--border-ink)]/20'
                    }`}
                >
                  {sc.tab}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-12">
            {/* Mobile Feature Switcher */}
            <div className="flex md:hidden flex-wrap gap-1.5 px-4 pt-4">
              {OVERVIEW_FEATURES.map((feat) => (
                <button
                  key={feat.id}
                  type="button"
                  onClick={() => setSelectedFeature(feat.id)}
                  className={`px-2.5 py-1.5 rounded-lg text-[11px] font-medium transition-all cursor-pointer ${
                    selectedFeature === feat.id
                      ? 'bg-[var(--accent-soft)] text-[var(--ink-primary)] font-semibold'
                      : 'bg-[var(--surface-muted)]/30 text-[var(--ink-secondary)] hover:bg-[var(--surface-muted)]/60'
                  }`}
                >
                  {feat.label}
                </button>
              ))}
            </div>

            <div className="hidden md:flex md:col-span-3 flex-col justify-between p-4 border-r border-[var(--border-subtle)] bg-[var(--bg-sidebar)]">
              <div className="space-y-1.5">
                {OVERVIEW_FEATURES.map((feat) => (
                  <button
                    key={feat.id}
                    type="button"
                    onClick={() => setSelectedFeature(feat.id)}
                    className={`w-full text-left px-3 py-2 rounded-lg text-xs font-medium transition-all cursor-pointer ${
                      selectedFeature === feat.id
                        ? 'bg-[var(--accent-soft)] text-[var(--ink-primary)] font-semibold shadow-xs'
                        : 'text-[var(--ink-secondary)] hover:bg-[var(--surface-muted)]/50 hover:text-[var(--ink-primary)]'
                    }`}
                  >
                    {feat.label}
                  </button>
                ))}
              </div>
              <div className="pt-4 border-t border-[var(--border-subtle)] text-[11px] font-mono-tech text-[var(--ink-muted)]">
                External APIs: <span className="text-[var(--accent-secondary)] font-semibold">0 (Offline)</span>
              </div>
            </div>

            <div className="md:col-span-9 p-5 sm:p-6 space-y-5">
              {selectedFeature === 'hub' && (
                <>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                    <div className="p-3.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-muted)]/30">
                      <div className="font-mono-tech text-[10px] uppercase text-[var(--ink-muted)]">Storage Engine</div>
                      <div className="text-sm font-bold font-mono-tech text-[var(--ink-primary)] mt-1">SQLite WAL + FTS5</div>
                    </div>
                    <div className="p-3.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-muted)]/30">
                      <div className="font-mono-tech text-[10px] uppercase text-[var(--ink-muted)]">Vector Index</div>
                      <div className="text-sm font-bold font-mono-tech text-[var(--accent-secondary)] mt-1">FlatIP / HNSW-SQ8</div>
                    </div>
                    <div className="p-3.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-muted)]/30">
                      <div className="font-mono-tech text-[10px] uppercase text-[var(--ink-muted)]">Chunking &amp; Dedup</div>
                      <div className="text-sm font-bold text-[var(--accent-tertiary)] mt-1">300-tok · MD5 ✓</div>
                    </div>
                  </div>
                  <div className="p-4 rounded-xl border border-[var(--border-subtle)] bg-white space-y-2.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-sm font-bold text-[var(--ink-primary)]">Indexed Workspace Corpus ({scenario.tab})</span>
                      <span className="font-mono-tech text-[10px] text-[var(--ink-muted)]">{scenario.corpusLabel}</span>
                    </div>
                    <div className="space-y-2">
                      {scenario.hubDocs.map((d) => (
                        <div key={d.name} className="flex items-center justify-between px-3 py-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--surface-muted)]/20 text-xs">
                          <span className="font-medium text-[var(--ink-primary)] truncate">{d.name}</span>
                          <div className="flex items-center gap-2 shrink-0">
                            <span className="font-mono-tech text-[10px] text-[var(--ink-muted)]">{d.chunks} chunks · {d.section}</span>
                            <span className="font-mono-tech text-[10px] px-2 py-0.5 rounded-full bg-[var(--accent-soft)] text-[var(--ink-primary)] font-semibold">{d.extraction}</span>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </>
              )}

              {selectedFeature === 'search' && (
                <>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                    <div className="p-3.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-muted)]/30">
                      <div className="font-mono-tech text-[10px] uppercase text-[var(--ink-muted)]">Search Latency</div>
                      <div className="text-xl font-bold font-mono-tech text-[var(--ink-primary)] mt-0.5">{scenario.latency}</div>
                    </div>
                    <div className="p-3.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-muted)]/30">
                      <div className="font-mono-tech text-[10px] uppercase text-[var(--ink-muted)]">Hybrid MRR@10</div>
                      <div className="text-xl font-bold font-mono-tech text-[var(--accent-secondary)] mt-0.5">{scenario.mrr}</div>
                    </div>
                    <div className="p-3.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-muted)]/30">
                      <div className="font-mono-tech text-[10px] uppercase text-[var(--ink-muted)]">Evidence Status</div>
                      <div className="text-sm font-bold text-[var(--accent-tertiary)] mt-1.5">Verified ✓</div>
                    </div>
                  </div>
                  <div className="p-4 rounded-xl border border-[var(--border-subtle)] bg-white space-y-2.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-sm font-bold text-[var(--ink-primary)]">{scenario.query}</span>
                      <span className="font-mono-tech text-[10px] text-[var(--ink-muted)]">{scenario.corpusLabel}</span>
                    </div>
                    <p className="text-xs sm:text-sm text-[var(--ink-secondary)] leading-relaxed">{scenario.finding}</p>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                    {scenario.sources.map((src, i) => (
                      <div
                        key={i}
                        className="flex items-center justify-between px-3.5 py-2.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-muted)]/25 text-xs"
                      >
                        <span className="font-medium text-[var(--ink-primary)] truncate">
                          <span className="font-mono-tech font-bold text-[var(--accent-secondary)] mr-1.5">[{i + 1}]</span>
                          {src.doc} · p.{src.page}
                        </span>
                        <span className="font-mono-tech text-[10px] px-2 py-0.5 rounded-full bg-[var(--accent-soft)] text-[var(--ink-primary)] font-semibold shrink-0 ml-2">
                          {src.method}
                        </span>
                      </div>
                    ))}
                  </div>
                </>
              )}

              {selectedFeature === 'agentic' && (
                <>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                    <div className="p-3.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-muted)]/30">
                      <div className="font-mono-tech text-[10px] uppercase text-[var(--ink-muted)]">Pipeline Stages</div>
                      <div className="text-xl font-bold font-mono-tech text-[var(--ink-primary)] mt-0.5">6 / 6</div>
                    </div>
                    <div className="p-3.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-muted)]/30">
                      <div className="font-mono-tech text-[10px] uppercase text-[var(--ink-muted)]">Rerank Budget</div>
                      <div className="text-xl font-bold font-mono-tech text-[var(--accent-secondary)] mt-0.5">700ms Cap</div>
                    </div>
                    <div className="p-3.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-muted)]/30">
                      <div className="font-mono-tech text-[10px] uppercase text-[var(--ink-muted)]">Prompt Guard</div>
                      <div className="text-sm font-bold text-[var(--accent-tertiary)] mt-1.5">&lt;source&gt; XML ✓</div>
                    </div>
                  </div>
                  <div className="p-4 rounded-xl border border-[var(--border-subtle)] bg-white space-y-3">
                    <div className="flex flex-wrap gap-1.5">
                      {scenario.agenticStages.map((st, idx) => (
                        <span key={st} className="font-mono-tech text-[10px] px-2.5 py-1 rounded-full bg-[var(--accent-soft)] text-[var(--ink-primary)] font-semibold">
                          {idx + 1}. {st}
                        </span>
                      ))}
                    </div>
                    <p className="text-xs sm:text-sm text-[var(--ink-secondary)] leading-relaxed">{scenario.finding}</p>
                    <div className="text-[11px] font-mono-tech text-[var(--ink-muted)] pt-1 border-t border-[var(--border-subtle)]">
                      AnswerCard Fallback: Extract-only verbatim grounding · 0 hallucinated citations
                    </div>
                  </div>
                </>
              )}

              {selectedFeature === 'graph' && (
                <>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                    <div className="p-3.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-muted)]/30">
                      <div className="font-mono-tech text-[10px] uppercase text-[var(--ink-muted)]">Graph Algorithm</div>
                      <div className="text-sm font-bold font-mono-tech text-[var(--ink-primary)] mt-1">O(E) PageRank</div>
                    </div>
                    <div className="p-3.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-muted)]/30">
                      <div className="font-mono-tech text-[10px] uppercase text-[var(--ink-muted)]">Top Authority</div>
                      <div className="text-sm font-bold font-mono-tech text-[var(--accent-secondary)] mt-1 truncate">{scenario.graphTopNodes[0].name}</div>
                    </div>
                    <div className="p-3.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-muted)]/30">
                      <div className="font-mono-tech text-[10px] uppercase text-[var(--ink-muted)]">Dangling Mass</div>
                      <div className="text-sm font-bold text-[var(--accent-tertiary)] mt-1">Redistributed ✓</div>
                    </div>
                  </div>
                  <div className="p-4 rounded-xl border border-[var(--border-subtle)] bg-white space-y-2.5">
                    <div className="text-xs font-bold text-[var(--ink-primary)]">PageRank-Weighted Entities &amp; Documents ({scenario.tab})</div>
                    <div className="space-y-2">
                      {scenario.graphTopNodes.map((node) => (
                        <div key={node.name} className="space-y-1">
                          <div className="flex items-center justify-between text-xs">
                            <span className="font-mono-tech font-medium text-[var(--ink-primary)]">{node.name}</span>
                            <span className="font-mono-tech text-[10px] text-[var(--ink-muted)]">{node.kind} · PR {node.pagerank.toFixed(2)}</span>
                          </div>
                          <div className="h-1.5 rounded-full bg-[var(--surface-muted)]/40 overflow-hidden">
                            <div className="h-full rounded-full bg-[var(--accent-secondary)]" style={{ width: `${Math.round(node.pagerank * 100)}%` }} />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </>
              )}

              {selectedFeature === 'eval' && (
                <>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                    <div className="p-3.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-muted)]/30">
                      <div className="font-mono-tech text-[10px] uppercase text-[var(--ink-muted)]">nDCG@10</div>
                      <div className="text-xl font-bold font-mono-tech text-[var(--ink-primary)] mt-0.5">{scenario.evalMetrics.ndcg}</div>
                    </div>
                    <div className="p-3.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-muted)]/30">
                      <div className="font-mono-tech text-[10px] uppercase text-[var(--ink-muted)]">judged@10</div>
                      <div className="text-xl font-bold font-mono-tech text-[var(--accent-secondary)] mt-0.5">{scenario.evalMetrics.judged}</div>
                    </div>
                    <div className="p-3.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--surface-muted)]/30">
                      <div className="font-mono-tech text-[10px] uppercase text-[var(--ink-muted)]">Bootstrap 95% CI</div>
                      <div className="text-sm font-bold text-[var(--accent-tertiary)] mt-1.5">{scenario.evalMetrics.ci}</div>
                    </div>
                  </div>
                  <div className="p-4 rounded-xl border border-[var(--border-subtle)] bg-white space-y-2.5">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-bold text-[var(--ink-primary)]">Retrieval Telemetry &amp; Cache ({scenario.tab})</span>
                      <span className="font-mono-tech text-[10px] text-[var(--accent-secondary)] font-semibold">L1/L2 Cache Hit: {scenario.evalMetrics.cacheHit}</span>
                    </div>
                    <p className="text-xs text-[var(--ink-secondary)]">
                      Evaluated with Precision@K, Recall@K, MRR@10, nDCG@10, judged@K hole diagnostics, SQuAD answer normalization, and 1,000-resample paired bootstrap CIs.
                    </p>
                  </div>
                </>
              )}
            </div>
          </div>
        </div>
      </section>

      {/* 5-Step "How It Works" Horizontal Flow */}
      <section id="workflow" className="max-w-5xl mx-auto px-4 sm:px-6 py-12 border-t border-[var(--border-ink)]/10">
        <div className="text-center mb-8">
          <span
            className="inline-block font-mono-tech text-[10px] font-semibold uppercase tracking-[0.14em] px-3 py-1 rounded-full mb-3"
            style={{ backgroundColor: 'var(--accent-soft)', color: 'var(--ink-primary)' }}
          >
            How It Works
          </span>
          <h2 className="font-serif-editorial text-3xl sm:text-4xl text-[var(--ink-primary)]">
            From scattered documents to connected knowledge.
          </h2>
          <p className="text-sm text-[var(--ink-secondary)] mt-1">
            An intelligent local pipeline that understands, retrieves, and verifies information.
          </p>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-5 gap-3">
          {PIPELINE_STEPS.map((st, idx) => (
            <div
              key={st.title}
              className="relative p-4 rounded-2xl border border-[var(--border-ink)]/12 bg-[var(--surface-paper)] text-center shadow-xs"
            >
              <div
                className="w-8 h-8 mx-auto rounded-full flex items-center justify-center font-mono-tech text-xs font-bold mb-2.5"
                style={{
                  backgroundColor:
                    idx % 2 === 0 ? 'var(--accent-secondary-soft)' : 'var(--accent-tertiary-soft)',
                  color: idx % 2 === 0 ? 'var(--accent-secondary)' : 'var(--accent-tertiary)',
                }}
              >
                0{idx + 1}
              </div>
              <div className="text-xs font-bold text-[var(--ink-primary)]">{st.title}</div>
              <div className="text-[11px] font-mono-tech text-[var(--ink-muted)] mt-0.5">
                {st.sub}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* 4-Card "Powerful Features" Grid */}
      <section id="features" className="max-w-5xl mx-auto px-4 sm:px-6 py-12 border-t border-[var(--border-ink)]/10">
        <div className="text-center mb-9">
          <span
            className="inline-block font-mono-tech text-[10px] font-semibold uppercase tracking-[0.14em] px-3 py-1 rounded-full mb-3"
            style={{ backgroundColor: 'var(--accent-soft)', color: 'var(--ink-primary)' }}
          >
            Powerful Features
          </span>
          <h2 className="font-serif-editorial text-3xl sm:text-4xl text-[var(--ink-primary)]">
            Built for deeper research and smarter discovery.
          </h2>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {[
            {
              title: 'Hybrid Search',
              desc: 'Combine classical BM25 and semantic signals for precise, identifier-safe results.',
              bg: 'var(--accent-secondary-soft)',
              color: 'var(--accent-secondary)',
              icon: (
                <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.8" d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
                </svg>
              ),
            },
            {
              title: 'Knowledge Graph',
              desc: 'Explore connected concepts visually across your private documents.',
              bg: 'var(--accent-tertiary-soft)',
              color: 'var(--accent-tertiary)',
              icon: (
                <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.8" d="M7 12l3-3 3 3 4-4M8 21l4-4 4 4M3 4h18M4 4h16v12a1 1 0 01-1 1H5a1 1 0 01-1-1V4z" />
                </svg>
              ),
            },
            {
              title: 'Evaluation Center',
              desc: 'Benchmark retrieval with MRR@10, NDCG@10, and RAGAS quality metrics.',
              bg: 'var(--accent-soft)',
              color: 'var(--ink-primary)',
              icon: (
                <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.8" d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z" />
                </svg>
              ),
            },
            {
              title: 'Research Replay',
              desc: 'Trace and replay every stage of your SSE agentic research workflow.',
              bg: 'var(--surface-muted)',
              color: 'var(--ink-primary)',
              icon: (
                <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.8" d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z" />
                </svg>
              ),
            },
          ].map((feat) => (
            <div
              key={feat.title}
              className="p-5 rounded-2xl border border-[var(--border-ink)]/12 bg-[var(--surface-paper)] flex flex-col justify-between gap-4 shadow-xs"
            >
              <div>
                <div
                  className="w-10 h-10 rounded-xl flex items-center justify-center mb-3.5"
                  style={{ backgroundColor: feat.bg, color: feat.color }}
                >
                  {feat.icon}
                </div>
                <h3 className="text-sm font-bold text-[var(--ink-primary)]">{feat.title}</h3>
                <p className="text-xs text-[var(--ink-secondary)] leading-relaxed mt-1.5">
                  {feat.desc}
                </p>
              </div>
              <Link
                href="/app"
                className="text-xs font-semibold text-[var(--accent-secondary)] hover:underline"
              >
                Open module →
              </Link>
            </div>
          ))}
        </div>
      </section>

      {/* Dark Privacy Showcase Banner */}
      <section className="max-w-5xl mx-auto px-4 sm:px-6 py-8">
        <div className="rounded-2xl bg-[#14172B] text-white p-7 sm:p-10 flex flex-col md:flex-row items-center justify-between gap-8 shadow-lg">
          <div className="flex items-start gap-5 max-w-xl">
            <div className="w-12 h-12 rounded-2xl bg-white/10 border border-white/15 flex items-center justify-center shrink-0">
              <svg className="w-6 h-6 text-indigo-300" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.8" d="M12 15v2m-6 4h12a2 2 0 002-2v-6a2 2 0 00-2-2H6a2 2 0 00-2 2v6a2 2 0 002 2zm10-10V7a4 4 0 00-8 0v4h8z" />
              </svg>
            </div>
            <div>
              <h2 className="font-serif-editorial text-3xl sm:text-4xl text-white leading-tight">
                Your knowledge should remain yours.
              </h2>
              <p className="text-xs sm:text-sm text-slate-300 mt-2 leading-relaxed">
                Docudex runs entirely on your device. No cloud LLMs, no external API keys, and no
                data leaks—just complete privacy and control for your organization.
              </p>
              <Link
                href="/app"
                className="inline-block mt-4 px-5 py-2.5 rounded-full text-xs font-semibold bg-[var(--accent-primary)] text-[var(--accent-primary-text)] hover:opacity-90 transition-opacity"
              >
                Upload Private Docs →
              </Link>
            </div>
          </div>

          <div className="w-full md:w-56 p-4 rounded-xl bg-white/5 border border-white/10 font-mono-tech text-[11px] text-slate-300 space-y-2 shrink-0">
            <div className="flex justify-between">
              <span className="text-slate-400">Cloud Calls</span>
              <span className="text-emerald-400 font-bold">0</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Storage</span>
              <span className="text-white">Local Disk</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Synthesis</span>
              <span className="text-indigo-300">On-Premise</span>
            </div>
          </div>
        </div>
      </section>

      {/* RAGAS Evaluation Split Section */}
      <section id="benchmarks" className="max-w-5xl mx-auto px-4 sm:px-6 py-12">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
          {/* Chart Card */}
          <div className="lg:col-span-7 rounded-2xl border border-[var(--border-ink)]/12 bg-[var(--surface-paper)] p-6 shadow-xs">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-5">
              <span className="text-xs font-bold text-[var(--ink-primary)]">
                RAGAS Evaluation Results
              </span>
              <div className="flex items-center gap-3 text-[11px] font-mono-tech text-[var(--ink-secondary)]">
                <span className="inline-flex items-center gap-1">
                  <span className="w-2 h-2 rounded-full" style={{ backgroundColor: 'var(--accent-secondary)' }} />
                  Hybrid
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="w-2 h-2 rounded-full" style={{ backgroundColor: 'var(--accent-primary)' }} />
                  Vector
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="w-2 h-2 rounded-full" style={{ backgroundColor: 'var(--accent-tertiary)' }} />
                  BM25
                </span>
              </div>
            </div>

            <div className="grid grid-cols-4 gap-2 sm:gap-4 items-end h-36 sm:h-40 pt-4 border-b border-[var(--border-subtle)]">
              {RAGAS_BARS.map((group) => (
                <div key={group.label} className="flex flex-col items-center h-full justify-end">
                  <div className="flex items-end gap-1 sm:gap-1.5 h-full w-full justify-center pb-2">
                    <div
                      className="w-2.5 sm:w-3 rounded-t-sm"
                      style={{ height: `${group.hybrid}%`, backgroundColor: 'var(--accent-secondary)' }}
                      title={`Hybrid: ${group.hybrid}%`}
                    />
                    <div
                      className="w-2.5 sm:w-3 rounded-t-sm"
                      style={{ height: `${group.vector}%`, backgroundColor: 'var(--accent-primary)' }}
                      title={`Vector: ${group.vector}%`}
                    />
                    <div
                      className="w-2.5 sm:w-3 rounded-t-sm"
                      style={{ height: `${group.bm25}%`, backgroundColor: 'var(--accent-tertiary)' }}
                      title={`BM25: ${group.bm25}%`}
                    />
                  </div>
                </div>
              ))}
            </div>
            <div className="grid grid-cols-4 gap-2 sm:gap-4 pt-2 text-center font-mono-tech text-[9px] sm:text-[10px] leading-tight text-[var(--ink-muted)]">
              {RAGAS_BARS.map((g) => (
                <span key={g.label}>{g.label}</span>
              ))}
            </div>
          </div>

          {/* Right Insights Copy */}
          <div className="lg:col-span-5 space-y-4">
            <span
              className="inline-block font-mono-tech text-[10px] font-semibold uppercase tracking-[0.14em] px-3 py-1 rounded-full"
              style={{ backgroundColor: 'var(--accent-soft)', color: 'var(--ink-primary)' }}
            >
              Research Insights
            </span>
            <h2 className="font-serif-editorial text-3xl sm:text-4xl text-[var(--ink-primary)] leading-tight">
              Evaluate. Compare. Improve.
            </h2>
            <p className="text-sm text-[var(--ink-secondary)] leading-relaxed">
              Run live benchmarks against your uploaded corpus, compare Hybrid RRF against
              vector-only and BM25 baselines, and inspect RAGAS scores in real time.
            </p>
            <Link
              href="/app"
              className="inline-block px-5 py-2.5 rounded-full text-xs font-semibold bg-[var(--accent-primary)] text-[var(--accent-primary-text)] border border-[var(--border-ink)]/25 hover:opacity-90 transition-opacity shadow-xs"
            >
              Open Evaluation Center →
            </Link>
          </div>
        </div>
      </section>

      {/* Bottom Docudex Strip CTA */}
      <section className="max-w-5xl mx-auto px-4 sm:px-6 pt-6 pb-14">
        <div
          className="rounded-2xl border border-[var(--border-ink)]/15 p-6 sm:p-8 flex flex-col md:flex-row items-center justify-between gap-6 shadow-xs"
          style={{ backgroundColor: 'var(--surface-muted)' }}
        >
          <div className="flex items-center gap-3.5">
            <div
              className="w-10 h-10 rounded-xl border border-[var(--border-ink)]/25 flex items-center justify-center font-extrabold text-base shrink-0"
              style={{
                backgroundColor: 'var(--accent-soft)',
                color: 'var(--accent-secondary)',
              }}
            >
              D
            </div>
            <div>
              <div className="text-base font-extrabold text-[var(--ink-primary)]">Docudex</div>
              <div className="font-serif-editorial italic text-xs text-[var(--ink-secondary)]">
                Search. Understand. Discover.
              </div>
            </div>
          </div>

          <div className="text-center md:text-left">
            <div className="text-sm sm:text-base font-bold text-[var(--ink-primary)]">
              Stop searching through documents. Start discovering knowledge.
            </div>
          </div>

          <Link
            href="/app"
            className="px-6 py-3 rounded-full text-xs sm:text-sm font-semibold bg-[var(--ink-primary)] text-white hover:opacity-90 transition-opacity whitespace-nowrap shadow-sm"
          >
            Launch Docudex →
          </Link>
        </div>
      </section>

      {/* Full Working Footer */}
      <footer className="border-t border-[var(--border-ink)]/15 py-7">
        <div className="max-w-5xl mx-auto px-4 sm:px-6 flex flex-col sm:flex-row items-center justify-between gap-4 text-xs text-[var(--ink-muted)]">
          <div className="font-mono-tech text-[11px] text-center sm:text-left">
            © 2026 Docudex. Built for private organizations, researchers &amp; curious minds.
          </div>

          <div className="flex flex-wrap items-center gap-5 font-medium">
            <button
              type="button"
              onClick={() => setFooterModal('privacy')}
              className="hover:text-[var(--ink-primary)] transition-colors cursor-pointer"
            >
              Privacy
            </button>
            <button
              type="button"
              onClick={() => setFooterModal('terms')}
              className="hover:text-[var(--ink-primary)] transition-colors cursor-pointer"
            >
              Terms
            </button>
            <button
              type="button"
              onClick={() => setFooterModal('support')}
              className="hover:text-[var(--ink-primary)] transition-colors cursor-pointer"
            >
              Support
            </button>

            <div className="h-3.5 w-px bg-[var(--border-ink)]/20" />

            <a
              href="https://github.com/Ankit-cs/HybridSearchEngine"
              target="_blank"
              rel="noopener noreferrer"
              aria-label="Docudex on GitHub"
              title="GitHub Repository"
              className="text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] transition-colors"
            >
              <svg className="w-4 h-4" fill="currentColor" viewBox="0 0 24 24">
                <path
                  fillRule="evenodd"
                  d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0112 6.844c.85.004 1.705.115 2.504.337 1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.019 10.019 0 0022 12.017C22 6.484 17.522 2 12 2z"
                  clipRule="evenodd"
                />
              </svg>
            </a>

            <a
              href="https://x.com"
              target="_blank"
              rel="noopener noreferrer"
              aria-label="Docudex on X"
              title="X (Twitter)"
              className="text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] transition-colors"
            >
              <svg className="w-4 h-4" fill="currentColor" viewBox="0 0 24 24">
                <path d="M18.244 2.25h3.308l-7.227 8.26 8.502 11.24H16.17l-5.214-6.817L4.99 21.75H1.68l7.73-8.835L1.254 2.25H8.08l4.713 6.231zm-1.161 17.52h1.833L7.084 4.126H5.117z" />
              </svg>
            </a>
          </div>
        </div>
      </footer>

      {/* Footer Info Modal (Privacy / Terms / Support) */}
      {footerModal && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/45 backdrop-blur-xs p-4"
          onClick={() => setFooterModal(null)}
        >
          <div
            className="editorial-card max-w-md w-full p-6 space-y-3"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-[var(--border-subtle)] pb-2.5">
              <h3 className="text-base font-bold text-[var(--ink-primary)] capitalize">
                Docudex {footerModal}
              </h3>
              <button
                type="button"
                onClick={() => setFooterModal(null)}
                className="text-xs font-mono-tech px-2 py-1 rounded-md hover:bg-[var(--surface-muted)] cursor-pointer"
              >
                Close
              </button>
            </div>
            {footerModal === 'privacy' && (
              <p className="text-xs sm:text-sm text-[var(--ink-secondary)] leading-relaxed">
                Docudex runs 100% offline on your local machine. Uploaded PDF, DOCX, TXT, and
                Markdown files are stored only in your local <code className="font-mono-tech">data/</code>{' '}
                directory and are never sent to external APIs or cloud LLMs.
              </p>
            )}
            {footerModal === 'terms' && (
              <p className="text-xs sm:text-sm text-[var(--ink-secondary)] leading-relaxed">
                Docudex is open-source software released under the MIT License. You retain full
                ownership and control of all indexed documents and research outputs generated
                within your local workspace.
              </p>
            )}
            {footerModal === 'support' && (
              <div className="text-xs sm:text-sm text-[var(--ink-secondary)] leading-relaxed space-y-2">
                <p>
                  Need help setting up the FastAPI backend or Next.js frontend? Check the full
                  setup guide in <code className="font-mono-tech">readme.md</code> or open an
                  issue on GitHub.
                </p>
                <a
                  href="https://github.com/Ankit-cs/HybridSearchEngine/issues"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-block font-semibold text-[var(--accent-secondary)] hover:underline"
                >
                  Open GitHub Issues →
                </a>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
