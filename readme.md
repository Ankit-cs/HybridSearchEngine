# <img src="frontend/public/docudex-logo.jpg" alt="Docudex Logo" width="42" height="42" align="top"> Docudex — Private Offline Knowledge Discovery & Hybrid Search Platform

**Search. Understand. Discover.**

**Docudex** is an autonomous, self-correcting, **100% offline AI research and hybrid search platform** built for **private organizations and local knowledge bases**. Built from scratch with **FastAPI (Python)** and **Next.js 16 (TypeScript)**, it combines classical lexical retrieval (**BM25**), semantic vector search (**FAISS**), **Reciprocal Rank Fusion (RRF)**, **Learning-to-Rank (LightGBM)**, **GraphRAG**, and **Corrective RAG (CRAG)** into a cohesive, on-premise product.

All document parsing, chunking, indexing, retrieval, graph construction, and citation-grounded synthesis run **strictly locally**—with **zero external API keys, zero cloud LLMs, and zero data leaving your machine**.

**Live Demo:** [https://docudex.vercel.app](https://docudex.vercel.app)

---

## Table of Contents

1. [Why Docudex?](#why-docudex)
2. [Core Platform Modules](#core-platform-modules)
3. [Signature Features](#signature-features)
4. [Retrieval & Storage Architecture](#retrieval--storage-architecture)
5. [Dual-Theme Editorial UI](#dual-theme-editorial-ui)
6. [Project Structure](#project-structure)
7. [Fresh Setup & Running Locally](#fresh-setup--running-locally)
8. [API Reference](#api-reference)
9. [Evaluation & Benchmarks](#evaluation--benchmarks)
10. [Tech Stack](#tech-stack)
11. [License](#license)

---

## Why Docudex?

| System Type | How It Works | Limitation |
| :--- | :--- | :--- |
| **Traditional Search** | Matches keywords only | Misses conceptual intent and paraphrased questions |
| **Basic Vector RAG** | Embeds chunks and prompts a cloud LLM | Struggles with exact IDs/acronyms, leaks private data to external APIs, hallucinates on weak context |
| **Docudex** | **Hybrid BM25 + Vector + Graph + Evidence Grader (100% Offline)** | Searches, evaluates evidence confidence, self-corrects via query expansion, and cites exact pages locally |

### Primary Use Cases
- **Private Organization Knowledge**: Internal policies, compliance manuals, HR handbooks, and operational SOPs.
- **Research Intelligence**: Technical papers, literature reviews, and architecture comparisons with page-level citations.
- **Engineering & Developer Docs**: API specifications, system design docs, and post-mortems where exact identifiers matter.

---

## Core Platform Modules

Docudex is organized into **6 integrated workspace modules**:

### 01. Knowledge Hub
- Upload **PDF**, **DOCX**, **TXT**, **Markdown (`.md`)**, and **HTML** documents directly from the UI, or import from **arXiv** (with automatic **OpenAlex** fallback) and public URLs.
- **Unicode & Sentence-Bounded Chunking**: Index/query-symmetric Unicode NFKC + accent folding (`UnicodeTextAnalyzer`), abbreviation-aware sentence splitting, `tiktoken` (`cl100k_base`) 300-token bounded chunks with `<20`-word tail merging, `[Document | Section]` title grounding, and MD5 `chunk_hash` deduplication.
- **Adaptive PDF + OCR Pipeline**: Extracts digital PDFs natively via `pypdf` and triggers an optional fallback OCR chain (`rapidocr` -> `tesseract`) on low-text/scanned pages, plus on-demand single-page re-OCR (`POST /api/v1/documents/{doc_id}/pages/{page_number}/reocr`).
- **SQLite WAL + FTS5 + Persistent FAISS**: Stores documents, chunks, FTS5 full-text indexes, and L1/L2 semantic caches in `data/knowledge_hub.db` (auto-migrating legacy `knowledge_hub.json`), with disk-persisted FAISS vectors (`IndexFlatIP` auto-upgrading to `IndexHNSWSQ` int8 at 10k+ chunks) and a 48D **Randomized LSA** zero-GPU fallback. Multi-tenant isolation is supported via `kb_id`.

### 02. Hybrid Search, 3-Mode Comparison & Offline Translation
- **3-Mode Toggle & Side-by-Side Comparison (`Compare All 3`)**: Switch between **Keyword (BM25)**, **Semantic**, and **Hybrid** or run all three side-by-side in a 3-column comparison grid with inline **Expand** and **Full View** inspection modals to demonstrate how Hybrid Search solves both the lexical gap and semantic drift.
- **Pluggable Fusion & Discrepancy Guards**: Supports **Weighted RRF (`k=60`)**, **DBSF** (Distribution-Based Score Fusion), and **Synergy + BM25 Discrepancy** scoring, followed by a `700ms` budget-bounded `CrossEncoder` + proper-case topic-alignment reranker (`BudgetedReranker`), two-pass SHA-256/cosine deduplication, and **MMR diversification**.
- **Boolean AST & Multimodal Query Syntax**: Supports `type:pdf`, `category:...`, `section:methods`, `"exact phrase"`, `-exclude`, and Boolean `AND`/`OR`/`NOT`/`(...)`, separating `keyword_text()` from `semantic_text()` so `-exclude` terms never bias dense vector search.
- **Verified Recovery Planner**: When queries return empty or weak matches, executes candidate relaxations (`drop_filters`, `relax_quotes`, `relax_boolean`, `spellcheck`) and returns suggestions with verified hit counts.
- **100% Offline Multi-Language Response Translation**: Translates AI summaries, search snippets, comparison cards, and Agentic Research reports into Hindi, Marathi, Spanish, French, German, Japanese, Chinese, or Arabic using locally cached `facebook/nllb-200-distilled-600M` (or local Ollama).

### 03. Agentic Research (Live SSE Workflow)
- Streams real-time backend state transitions over **Server-Sent Events (`GET /api/v1/agent/stream`)**.
- Executes all planned `sub_questions`, runs `BudgetedReranker`, triggers **PRF (Pseudo-Relevance Feedback) + entity expansion** on low-confidence evidence, isolates passages inside `<source>` prompt-injection guards, and outputs an extract-only `AnswerCard` alongside `citation_verification` (`supporting_excerpt`), `contradictions`, and `research_gaps`.

### 04. Knowledge Graph Explorer
- Builds a weighted document–concept graph and computes **O(E) PageRank** authority scores with dangling-node mass redistribution (`src/graph/pagerank.py`).
- Interactive 2D force-directed graph (`react-force-graph-2d`) with click-to-focus and zoom.

### 05. Evaluation & Telemetry Center
- Tracks rolling **`p50` / `p95` / `p99` latencies**, **L1 exact / L2 semantic cache hit rates**, and 3-state **CircuitBreaker** status (`GET /api/v1/search/telemetry`).
- Includes `Precision@K`, `Recall@K`, `MRR@K`, `nDCG@K`, `judged@K` hole diagnostics, SQuAD-style answer normalization, and **paired bootstrap 95% confidence intervals** (`src/evaluation/benchmark_suite.py`).

### 06. Research History & Interactive Landing Overview
- Persists past **Hybrid Search** and **Agentic Research** queries in `localStorage` with mode tags, timestamps, and measured latency (`ms`) for 1-click re-execution.
- All 5 workspace preview tabs (`01 Knowledge Hub` – `05 Evaluation`) and 3 domain scenarios on the landing page (`src/app/page.tsx`) are interactive.

---

## Signature Features

### Live Agentic Research Workflow (SSE)
Every agentic query streams 6 structured backend stages in real time:

1. **Query Analyzer** — Classifies query intent (`comparative`, `explanatory`, or `factual`).
2. **Research Planner** — Decomposes complex/comparative queries into targeted sub-questions.
3. **Hybrid Retrieval** — Executes BM25 + semantic retrieval across your local corpus.
4. **Cross-Encoder Reranker** — Re-scores candidate passages by relevance.
5. **Evidence Grader** — Evaluates top evidence confidence; if coverage is weak, emits a **Self-Corrected (Retry)** event and runs query expansion + re-retrieval.
6. **Answer Synthesizer** — Produces a source-grounded report with numbered inline citations (`[1]`, `[2]`).

### Evidence Explorer
Every answer and search result provides full provenance transparency:
- **Source Document Name** (e.g., `Architecture_Spec.pdf`)
- **Page Number** (exact PDF page or section)
- **Original Text Passage** (highlighted when clicking `[1]` citations)
- **Retrieval Method Badge** (`BM25`, `Semantic`, or `Both`)
- **Initial Rank** vs. **Rerank Score**

### Live Pipeline Telemetry
Inspired by real-time systems observability, the telemetry panel tracks live millisecond execution across:
- **Client** (real-time `requestAnimationFrame` clock while awaiting response)
- **BM25 + Expand** (lexical retrieval & query expansion latency)
- **Semantic + LTR** (vector reranking & LightGBM scoring latency)
- **Local Synthesis** (citation-grounded answer generation latency)
- Includes a **Latency History** bar chart, **p99** calculation, **Query** count, and **Replay Flow** control.

---

## Retrieval & Storage Architecture

Under the hood, Docudex's `backend/src/` engine supports a modular, production-inspired IR stack:

### Core Search & Tokenization
- **BM25 Ranking**: Okapi BM25 ($k_1 = 1.5, b = 0.75$) with title-aware boosting and inverted indexing.
- **Sub-word Tokenization**: Supports `tiktoken` (`cl100k_base`) and `gigatoken` BPE for compound technical terms.

### Semantic Search & Hybrid Fusion
- **Transformer Embeddings**: `all-MiniLM-L6-v2` cosine similarity with **FAISS** (`IndexFlatIP`, `IndexHNSWFlat`, `IVF-PQ`) and memory-mapped loading (`faiss.IO_FLAG_MMAP`).
- **Weighted Reciprocal Rank Fusion (RRF)**:
  $$\text{RRF}(d) = \frac{w_{\text{bm25}}}{60 + \text{rank}_{\text{bm25}}(d)} + \frac{w_{\text{semantic}}}{60 + \text{rank}_{\text{semantic}}(d)}$$
- **Cross-Encoder Reranking**: `ms-marco-MiniLM-L-6-v2` for fine-grained top-$k$ passage scoring.

### Learning-to-Rank (LightGBM LTR)
- **LambdaMART** gradient-boosted ranker trained with **Hard Negative Sampling** and **Optuna** hyperparameter tuning.
- Extracts 50+ query-document features (TF/IDF aggregations, semantic score, exact phrase match, term density, coverage ratios, and `graph_support_score`).

### Enterprise Storage & Versioning Engine
- **Apache Parquet Document Store**: Columnar compressed document storage via `pandas` / `pyarrow`.
- **Vector Quantization**: Supports F16 (50% reduction), I8 (75% reduction), and PQ-Only storage modes.
- **Persistent FTS Index**: Disk-based SQLite full-text term index.
- **Dual Embeddings**: Combines content embeddings (text semantics) with context embeddings (section & surrounding context).
- **ACID Transactions & SQLite Catalog**: Begin/commit/rollback index writes, idempotent batch logging, snapshot versioning, and time-travel restore.
- **Geometric Pruning & Parallel Search**: Centroid + radius segment pruning and thread-pool concurrent search.
- **Agent Memory System**: `EpisodicMemoryStore` with importance decay and `WorkingMemoryBuffer` FIFO cache.

---

## Dual-Theme Editorial UI

Docudex features a **CSS-variable-driven dual-theme system** with an interactive **hover circle-fill dot switcher** in the header:

| Theme | Aesthetic | Surface & Borders | Primary Accents |
| :--- | :--- | :--- | :--- |
| **Blush Editorial** | Warm editorial paper | `#FBF8F6` cream-blush canvas, `#FFFFFF` cards, `1.5px` ink border | Dusty rose / berry (`#8C3B4A`), lavender (`#EAE2F8`), mint (`#DCF0DF`) |
| **Transit Signal** | High-contrast railway signal | `#FBF9E8` warm ivory canvas, `#FFFFFF` cards, `2px 3px 0` ink shadow | Signal yellow (`#FACC15`), cobalt blue (`#0B46C8`), amber-orange (`#EA580C`) |

- **Typography**: `Plus Jakarta Sans` for tight display headings, `Instrument Serif` (italic) for editorial subtitles, and `JetBrains Mono` for latency timers, ranks, and numbered eyebrows (`00 /` – `06 /`).
- **Cohesive Branding**: Theme-aware **`D`** monogram badge in the sidebar and custom **Docudex** favicon (`frontend/public/docudex-logo.jpg`).

---

## Project Structure

```text
HybridSearchEngine/
├── backend/
│   ├── api/
│   │   ├── app.py                     # FastAPI entrypoint (private-offline mode)
│   │   ├── deps.py                    # Dependency helpers
│   │   ├── routes/
│   │   │   ├── documents.py           # Knowledge Hub (upload, list, delete)
│   │   │   ├── search.py              # Hybrid search & Evidence Explorer
│   │   │   ├── agentic.py             # SSE Agentic Research & memory routes
│   │   │   ├── generate.py            # Local citation-grounded synthesis
│   │   │   ├── graph.py               # Dynamic concept graph endpoint
│   │   │   └── eval.py                # Retrieval & RAGAS evaluation endpoints
│   │   └── schemas/
│   │       └── search.py              # Pydantic request/response models
│   ├── src/
│   │   ├── agent/
│   │   │   ├── crag.py                # Corrective RAG workflow
│   │   │   ├── grounding.py           # <source> injection guard, citation verifier, AnswerCard, token budget
│   │   │   ├── llm_client.py          # 100% offline Ollama + query-aware extractive synthesizer
│   │   │   ├── memory.py              # Episodic & working memory
│   │   │   └── router.py              # Query intent router
│   │   ├── evaluation/
│   │   │   └── benchmark_suite.py     # nDCG, judged@K, SQuAD normalization & paired bootstrap CIs
│   │   ├── graph/
│   │   │   └── pagerank.py            # O(E) PageRank authority & concept graph builder
│   │   ├── indexer/                   # Inverted index, FTS, compression (lazy), parallel search
│   │   ├── metrics/
│   │   │   └── telemetry.py           # Rolling p50/p95/p99 telemetry & 3-state CircuitBreaker
│   │   ├── parser/
│   │   │   ├── adaptive_pdf.py        # Native PDF + RapidOCR/Tesseract fallback & page re-OCR
│   │   │   └── arxiv_fetcher.py       # arXiv Atom fetcher with OpenAlex fallback
│   │   ├── preprocessing/
│   │   │   └── advanced_chunker.py    # UnicodeTextAnalyzer & SentenceBoundedChunker (tiktoken + MD5)
│   │   ├── query/
│   │   │   └── query_pipeline.py      # Multimodal parser, Boolean AST compiler, PRF & RecoveryPlanner
│   │   ├── ranking/
│   │   │   └── hybrid_fusion.py       # Weighted RRF, DBSF, Synergy, BudgetedReranker & MMR
│   │   ├── semantic/                  # FAISS store, embeddings, cross-encoder, expander
│   │   ├── storage/
│   │   │   ├── knowledge_hub.py       # Private document store, hybrid pipeline & orchestration
│   │   │   ├── sqlite_store.py        # SQLite WAL + FTS5, L1/L2 cache, Flat/HNSW-SQ8 & 48D LSA
│   │   │   ├── acid.py                # ACID transaction manager
│   │   │   ├── catalog.py             # SQLite snapshot catalog
│   │   │   ├── document_store.py      # Parquet document store
│   │   │   ├── schema.py              # Schema evolution
│   │   │   └── time_travel.py         # Snapshot versioning & restore
│   │   └── utils/
│   │       ├── config.py              # Auto-creates data/ & logs/ directories
│   │       ├── logger.py
│   │       └── snippet.py
│   ├── scripts/                       # Training & benchmarking scripts
│   ├── tests/
│   │   └── test_hybrid_upgrades.py    # End-to-end unittest suite for all upgraded modules
│   └── requirements.txt
├── frontend/
│   ├── public/
│   │   └── docudex-logo.jpg           # Website favicon
│   ├── src/
│   │   ├── app/
│   │   │   ├── globals.css            # Dual-theme CSS tokens & animations
│   │   │   ├── layout.tsx             # Root layout, metadata, favicon & fonts
│   │   │   └── page.tsx               # 6-module Docudex workspace
│   │   ├── components/
│   │   │   ├── LivePipelineMonitor.tsx# Live ms telemetry & latency bar chart
│   │   │   ├── GraphExplorer.tsx      # 2D Force-directed Knowledge Graph
│   │   │   └── ThemeSwitcher.tsx      # Hover circle-fill dual-theme switcher
│   │   └── types.ts                   # TypeScript interfaces
│   ├── next.config.ts
│   ├── postcss.config.mjs
│   ├── tsconfig.json
│   └── package.json
├── data/                              # Auto-created at runtime (gitignored)
├── .gitignore
├── LICENSE
└── readme.md
```

---

## Fresh Setup & Running Locally

> **Note:** `data/`, `backend/venv/`, `backend/.venv/`, `frontend/node_modules/`, and `frontend/.next/` are excluded from Git. The `data/` directory and all required subdirectories (`uploads/`, `raw/`, `index/`, `snapshots/`, `fts/`, `episodic_memory/`, `working_memory/`) are **automatically created** on backend startup for any user.

### Prerequisites
- **Python 3.10+**
- **Node.js 20+** and **npm**

### 1. Clone the Repository

```powershell
git clone https://github.com/Ankit-cs/HybridSearchEngine.git
cd HybridSearchEngine
```

### 2. Backend Setup (FastAPI)

```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
.\venv\Scripts\python.exe -m uvicorn api.app:app --reload --port 8000
```

- **Swagger UI:** `http://localhost:8000/docs`
- **Health Check:** `http://localhost:8000/health` → `{"status": "ok", "version": "2.0", "mode": "private-offline"}`

### 3. Frontend Setup (Next.js 16)

Open a new terminal:

```powershell
cd frontend
npm install
npm run dev
```

- **Web App:** `http://localhost:3000`
- Optional environment variable in `frontend/.env.local`:
  ```env
  NEXT_PUBLIC_API_BASE_URL=http://localhost:8000
  ```

### 4. Quick Start Workflow
1. Open **http://localhost:3000** and navigate to **01 Knowledge Hub**.
2. Upload your private `PDF`, `DOCX`, `TXT`, `MD`, or `HTML` files.
3. Switch to **02 Hybrid Search** (or **Compare All 3**) and **03 Agentic Research (SSE)** to query your documents, watch live `ms` telemetry, and inspect page-level citations in the **Evidence Explorer**.

### 5. Live Fetching & Bulk Indexing Research Papers (500+ to 10,000 Docs)
With the backend running on port `8000`, open a second PowerShell terminal and run this script to fetch research papers across AI/RAG/IR topics (supports up to `200` papers per request via arXiv with automatic OpenAlex fallback, SHA-256 deduplication, and single-batch FAISS warming):

```powershell
$topics = @(
  "retrieval augmented generation RAG",
  "hybrid search BM25 dense retrieval",
  "reciprocal rank fusion information retrieval",
  "cross encoder neural reranking",
  "corrective retrieval augmented generation",
  "knowledge graph PageRank entity linking",
  "vector database HNSW approximate nearest neighbor",
  "learning to rank LambdaMART LightGBM",
  "query expansion pseudo relevance feedback",
  "hallucination detection citation verification LLM"
)

foreach ($topic in $topics) {
  $body = @{ query = $topic; max_results = 50; category = "Research" } | ConvertTo-Json
  $res = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/v1/documents/arxiv" -ContentType "application/json" -Body $body
  Write-Host "$topic -> Total Docs: $($res.stats.total_documents) | Total Chunks: $($res.stats.total_chunks)" -ForegroundColor Green
  Start-Sleep -Seconds 2
}
```

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns API health and `private-offline` mode |
| `GET` | `/api/v1/documents` | Lists all uploaded documents and corpus stats (`kb_id` aware) |
| `POST` | `/api/v1/documents/upload` | Uploads, parses (`deep_ocr` optional), chunks, and indexes a document |
| `POST` | `/api/v1/documents/{doc_id}/pages/{page_number}/reocr` | Re-runs OCR on a single PDF page and updates SQLite/FTS5/FAISS |
| `POST` | `/api/v1/documents/arxiv` | Fetches papers from arXiv (with automatic OpenAlex fallback) |
| `POST` | `/api/v1/documents/url` | Ingests a public HTTP/HTTPS webpage (with SSRF checks) |
| `DELETE` | `/api/v1/documents/{doc_id}` | Deletes a document and rebuilds indexes cleanly |
| `GET` | `/api/v1/search` | Hybrid search (`q`, `k`, `kb_id`, `retrieval_mode`, `fusion_mode=rrf|dbsf|score_space`, `profile=true`) |
| `GET` | `/api/v1/search/telemetry` | Rolling `p50`/`p95`/`p99` latencies, L1/L2 cache hit rates, and circuit breaker state |
| `POST` | `/api/v1/search/translate` | 100% offline batch translation via cached NLLB-200 or local Ollama |
| `GET` | `/api/v1/search/explain` | Hybrid search with Evidence Explorer & score breakdowns |
| `GET` | `/api/v1/search/generate` | Local citation-grounded answer synthesis |
| `GET` | `/api/v1/agent/stream` | SSE stream of the 6-stage agentic workflow (`AnswerCard`, `<source>` guard, verification) |
| `GET` | `/api/v1/agent/smart` | Non-streaming CRAG agentic endpoint |
| `GET` | `/api/v1/graph` | Dynamic PageRank-weighted concept-entity graph (`kb_id` aware) |
| `GET` | `/api/v1/eval` | Retrieval comparison & RAGAS evaluation metrics |
| `POST` | `/api/v1/eval/run` | Executes a live retrieval benchmark on the uploaded corpus |

### Offline Privacy Lockdown (`backend/.env`)

To guarantee zero outbound network calls at runtime (even for model checks or optional features), keep `GEMINI_API_KEY` blank and set:

```env
GEMINI_API_KEY=
ALLOW_ONLINE_TRANSLATION=false
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1
```

### Running Tests

```powershell
cd backend
.\venv\Scripts\python.exe -m unittest tests.test_hybrid_upgrades -v
```

---

## Evaluation & Benchmarks

Docudex includes built-in quantitative evaluation comparing retrieval strategies and RAGAS answer quality:

| Strategy | MRR@10 | NDCG@10 | Recall@10 | Avg Latency |
| :--- | :---: | :---: | :---: | :---: |
| **Hybrid RRF (BM25 + Semantic)** | **0.842** | **0.876** | **0.924** | 18.4 ms |
| Vector-Only | 0.641 | 0.698 | 0.785 | 14.2 ms |
| BM25-Only | 0.618 | 0.654 | 0.742 | 6.8 ms |

**RAGAS Quality Metrics:** Faithfulness (`91%`), Context Relevance (`88%`), Context Recall (`86%`), Answer Relevance (`93%`).

---

## Tech Stack

- **Backend**: Python, FastAPI, Uvicorn, Pydantic, PyPDF, NumPy, Pandas, PyArrow, FAISS, LightGBM, Sentence-Transformers, Tiktoken, SQLite
- **Frontend**: Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS v4 (`@tailwindcss/postcss`), `react-force-graph-2d`

---

## License

MIT License — see [LICENSE](LICENSE) for details.
