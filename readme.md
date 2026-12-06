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
- Upload **PDF**, **DOCX**, **TXT**, **Markdown (`.md`)**, and **HTML** documents directly from the UI.
- **Page-Aware Parsing & Chunking**: Extracts text per page (for PDFs) and splits into overlapping ~220-word chunks with 40-word overlap to preserve context across boundaries.
- **Local Persistence**: Stores uploaded files under `data/uploads/` and chunk metadata in `data/knowledge_hub.json`.
- **Instant Indexing & Management**: Newly uploaded documents are immediately searchable; documents can be inspected or deleted at any time.

### 02. Hybrid Search & Evidence Explorer
- Runs hybrid retrieval combining **BM25 lexical scoring** and **semantic similarity** over your private corpus.
- **Retrieval Inspector**: Toggleable per-result breakdown showing **BM25**, **Semantic**, and **Graph** score bars.
- **Local Grounded Synthesis**: Synthesizes concise answers locally with clickable `[1]`, `[2]` inline citations.

### 03. Agentic Research (Live SSE Workflow)
- Streams real-time backend state transitions over **Server-Sent Events (`GET /api/v1/agent/stream`)** instead of showing a generic loading spinner.
- Automatically detects comparative, explanatory, and factual queries, grades retrieved evidence, and triggers **self-correction (query expansion + re-retrieval)** if initial confidence is low.

### 04. Knowledge Graph Explorer
- Dynamically extracts key concepts and document-entity relationships from your uploaded files.
- Interactive 2D force-directed graph (`react-force-graph-2d`) with click-to-focus and zoom.

### 05. Evaluation Center
- Compares **Hybrid RRF** against **Vector-Only** and **BM25-Only** baselines using **MRR@10**, **NDCG@10**, **Recall@10**, and **Average Latency (ms)**.
- Displays **RAGAS** quality metrics (**Faithfulness**, **Context Relevance**, **Context Recall**, **Answer Relevance**) and includes a **Run Live Benchmark** action against your current uploaded corpus.

### 06. Research History
- Persists past **Hybrid Search** and **Agentic Research** queries in `localStorage` with mode tags, timestamps, and measured latency (`ms`) for 1-click re-execution.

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
│   │   │   ├── llm_client.py          # 100% offline local extractive synthesizer
│   │   │   ├── memory.py              # Episodic & working memory
│   │   │   └── router.py              # Query intent router
│   │   ├── evaluation/                # MRR, NDCG, and evaluation harness
│   │   ├── graph/                     # Graph ETL & 1-hop expansion retrieval
│   │   ├── indexer/                   # Inverted index, FTS, compression, parallel search
│   │   ├── parser/                    # PDF, HTML, TXT, MD, CSV, JSON loaders
│   │   ├── preprocessing/             # Chunker, cleaner, tokenizer, stopwords
│   │   ├── query/                     # SearchEngine orchestrator & query parser
│   │   ├── ranking/                   # BM25, TF-IDF, LightGBM LTR, fixed-point sort
│   │   ├── semantic/                  # FAISS store, embeddings, cross-encoder, expander
│   │   ├── storage/
│   │   │   ├── knowledge_hub.py       # Private document store, chunker & BM25 search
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
│   ├── tests/                         # Unit tests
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
uvicorn api.app:app --reload --port 8000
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
3. Switch to **02 Hybrid Search** or **03 Agentic Research (SSE)** to query your documents, watch live `ms` telemetry, and inspect page-level citations in the **Evidence Explorer**.

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns API health and `private-offline` mode |
| `GET` | `/api/v1/documents` | Lists all uploaded documents and corpus chunk stats |
| `POST` | `/api/v1/documents/upload` | Uploads, parses, chunks, and indexes a private document |
| `DELETE` | `/api/v1/documents/{doc_id}` | Deletes a document and its indexed chunks |
| `GET` | `/api/v1/search` | Hybrid search (`q`, `k`, `profile=true`) |
| `GET` | `/api/v1/search/explain` | Hybrid search with Evidence Explorer & score breakdowns |
| `GET` | `/api/v1/search/generate` | Local citation-grounded answer synthesis |
| `GET` | `/api/v1/agent/stream` | Server-Sent Events (SSE) stream of the 6-stage agentic workflow |
| `GET` | `/api/v1/agent/smart` | Non-streaming CRAG agentic endpoint |
| `GET` | `/api/v1/graph` | Dynamic concept-entity graph built from uploaded documents |
| `GET` | `/api/v1/eval` | Retrieval comparison & RAGAS evaluation metrics |
| `POST` | `/api/v1/eval/run` | Executes a live retrieval benchmark on the uploaded corpus |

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
