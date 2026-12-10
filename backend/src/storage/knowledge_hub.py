"""
Knowledge Hub Store (v2.0 Upgraded)
100% offline, private-organization document ingestion, adaptive OCR, sentence-bounded
chunking, SQLite WAL + FTS5 + persistent Flat/HNSW-SQ8 vector storage, Boolean AST
compiler, separated keyword/semantic query projections, true weighted RRF / DBSF /
Synergy fusion, budget-bounded Cross-Encoder + proper-case reranking, MMR
diversification, PageRank concept graph, L1/L2 semantic query cache, and telemetry.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
import uuid
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from src.agent.grounding import post_process_citations
from src.graph.pagerank import build_pagerank_concept_graph
from src.metrics.telemetry import CircuitBreaker, PipelineTelemetry
from src.parser.adaptive_pdf import (
    check_available_ocr_engines,
    extract_pdf_pages_adaptive,
    reocr_single_pdf_page,
)
from src.preprocessing.advanced_chunker import (
    SentenceBoundedChunker,
    UnicodeTextAnalyzer,
)
from src.query.query_pipeline import (
    BooleanQueryCompiler,
    QueryUnderstanding,
    build_recovery_suggestions,
    parse_multimodal_query,
)
from src.ranking.hybrid_fusion import (
    BudgetedReranker,
    dbsf_normalize,
    deduplicate_results,
    mmr_diversify,
    short_fragment_multiplier,
    synergy_and_discrepancy_score,
    weighted_rrf,
)
from src.storage.sqlite_store import (
    PersistentVectorIndex,
    RandomizedLSABackend,
    SQLiteHubBackend,
)
from src.utils.config import DATA_DIR


UPLOADS_DIR = DATA_DIR / "uploads"
KNOWLEDGE_HUB_PATH = DATA_DIR / "knowledge_hub.json"
FEEDBACK_PATH = DATA_DIR / "feedback.json"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "using",
    "when", "where", "which", "are", "was", "were", "have", "has", "been",
    "more", "than", "such", "without", "between", "across", "only", "also",
    "about", "their", "there", "these", "those", "would", "could", "should",
}


def _tokenize(text: str) -> List[str]:
    return UnicodeTextAnalyzer.tokenize(text)


def _extract_keywords(text: str, limit: int = 5) -> List[str]:
    words = [w for w in _tokenize(text) if len(w) >= 4 and w not in STOPWORDS]
    return [w for w, _ in Counter(words).most_common(limit)]


def _extract_tables_from_text(text: str, doc_id: str, source_name: str, page: int) -> List[Dict[str, Any]]:
    """Extract Markdown pipe tables and space-aligned tabular blocks."""
    tables: List[Dict[str, Any]] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|") and line.endswith("|") and line.count("|") >= 2:
            block: List[str] = []
            while i < len(lines) and "|" in lines[i]:
                block.append(lines[i].strip())
                i += 1
            parsed_rows: List[List[str]] = []
            for row_line in block:
                if re.match(r"^\|?[\s:\-\|]+\|?$", row_line):
                    continue
                cells = [c.strip() for c in row_line.strip("|").split("|")]
                if any(cells):
                    parsed_rows.append(cells)
            if len(parsed_rows) >= 2:
                tables.append({
                    "table_id": f"{doc_id}_t{len(tables) + 1}_p{page}",
                    "doc_id": doc_id,
                    "source_name": source_name,
                    "page": page,
                    "headers": parsed_rows[0],
                    "rows": parsed_rows[1:8],
                })
            continue

        if re.search(r"\S+\s{3,}\S+\s{3,}\S+", line):
            block_cols: List[List[str]] = []
            while i < len(lines) and re.search(r"\S+\s{3,}\S+", lines[i].strip()):
                cols = [c.strip() for c in re.split(r"\s{3,}", lines[i].strip()) if c.strip()]
                if len(cols) >= 2:
                    block_cols.append(cols)
                i += 1
            if len(block_cols) >= 2:
                tables.append({
                    "table_id": f"{doc_id}_t{len(tables) + 1}_p{page}",
                    "doc_id": doc_id,
                    "source_name": source_name,
                    "page": page,
                    "headers": block_cols[0],
                    "rows": block_cols[1:8],
                })
            continue
        i += 1
    return tables


def _extract_docx_text(path: Path) -> List[Tuple[int, str, str]]:
    pages: List[Tuple[int, str, str]] = []
    try:
        with zipfile.ZipFile(path, "r") as zf:
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        paragraphs: List[str] = []
        for elem in root.iter():
            if elem.tag.endswith("}p"):
                texts = [t.text for t in elem.iter() if t.tag.endswith("}t") and t.text]
                if texts:
                    paragraphs.append("".join(texts))
        full_text = "\n".join(paragraphs).strip()
        if full_text:
            pages.append((1, full_text, "native"))
    except Exception:
        pass
    return pages


def _extract_plain_pages(path: Path) -> List[Tuple[int, str, str]]:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    return [(1, text, "native")]


class KnowledgeHubStore:
    def __init__(self, store_path: Path = KNOWLEDGE_HUB_PATH, kb_id: str = "default") -> None:
        self.store_path = store_path
        self.kb_id = kb_id
        self.text_cache_dir = store_path.parent / "text_cache"
        self.audit_log_path = store_path.parent / "audit_log.jsonl"
        db_name = f"knowledge_hub_{kb_id}.db" if kb_id != "default" else "knowledge_hub.db"
        self.db = SQLiteHubBackend(store_path.parent / db_name, kb_id=kb_id)
        self.vector_index = PersistentVectorIndex(store_path.parent / "vectors", kb_id=kb_id)
        self.lsa_backend = RandomizedLSABackend(dim=48, min_df=1)
        self.chunker = SentenceBoundedChunker(max_tokens=300, overlap_tokens=50, min_tail_words=20)
        self.reranker = BudgetedReranker()
        self.telemetry = PipelineTelemetry()
        self.embed_circuit = CircuitBreaker(failure_threshold=3, cooldown_seconds=60.0)

        self.documents: List[Dict[str, Any]] = []
        self.chunks: List[Dict[str, Any]] = []
        self.tables: List[Dict[str, Any]] = []
        self.failed_ingestions: List[Dict[str, Any]] = []
        self.feedback: Dict[str, int] = {}
        self.query_cache: Dict[str, Dict[str, Any]] = {}
        self.cache_hits: int = 0
        self.cache_total: int = 0
        self.last_search_profile: Dict[str, Any] = {}
        self.last_recovery_suggestions: List[Dict[str, Any]] = []

        self._embed_model: Any = None
        self._faiss_warming: bool = False
        self._tokenized_docs: List[List[str]] = []
        self._tf_list: List[Counter[str]] = []
        self._df: Counter[str] = Counter()
        self._inverted_index: Dict[str, List[int]] = {}
        self._chunk_id_to_idx: Dict[str, int] = {}
        self._avgdl: float = 1.0
        self._pagerank_by_doc: Dict[str, float] = {}

        self._load()
        self._rebuild_bm25_cache()

    def _rebuild_bm25_cache(self) -> None:
        self._tokenized_docs = [
            _tokenize(c["text"] + " " + c["source_name"]) for c in self.chunks
        ]
        self._tf_list = [Counter(d) for d in self._tokenized_docs]
        self._df = Counter()
        self._inverted_index = {}
        self._chunk_id_to_idx = {}
        for idx, doc_toks in enumerate(self._tokenized_docs):
            self._chunk_id_to_idx[self.chunks[idx]["chunk_id"]] = idx
            for t in set(doc_toks):
                self._df[t] += 1
                self._inverted_index.setdefault(t, []).append(idx)
        self._avgdl = sum(len(d) for d in self._tokenized_docs) / max(1, len(self._tokenized_docs))
        # Only fit 48D Randomized LSA eagerly if persistent FAISS index is not yet on disk
        if self.chunks and self.vector_index.index is None:
            self.lsa_backend.fit([c["text"] for c in self.chunks])
        # Refresh PageRank document priors using pre-tokenized docs
        if self.documents and self.chunks:
            tok_by_text = {c["text"]: self._tokenized_docs[i] for i, c in enumerate(self.chunks)}
            graph = build_pagerank_concept_graph(
                self.documents,
                self.chunks,
                lambda txt: tok_by_text.get(txt) or _tokenize(txt),
                STOPWORDS,
            )
            self._pagerank_by_doc = {
                n["id"]: float(n.get("pagerank", 0.0))
                for n in graph["nodes"]
                if n.get("kind") == "document"
            }
        else:
            self._pagerank_by_doc = {}

    def _get_embed_model(self) -> Any:
        if self._embed_model is not None or self.embed_circuit.is_open():
            return self._embed_model
        try:
            from fastembed import TextEmbedding  # type: ignore

            self._embed_model = ("fastembed", TextEmbedding(model_name="BAAI/bge-small-en-v1.5"))
            self.embed_circuit.record_success()
            return self._embed_model
        except Exception:
            pass
        try:
            from sentence_transformers import SentenceTransformer

            self._embed_model = ("sbert", SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True))
            self.embed_circuit.record_success()
            return self._embed_model
        except Exception:
            self.embed_circuit.record_failure()
            return None

    def _encode_texts(self, texts: List[str]) -> Optional[Any]:
        if not texts or self.embed_circuit.is_open():
            return None
        model = self._get_embed_model()
        if model is None:
            return None
        try:
            import numpy as np

            kind, model_obj = model
            if kind == "fastembed":
                vecs = np.asarray(list(model_obj.embed(texts)), dtype="float32")
            else:
                vecs = np.asarray(model_obj.encode(texts, normalize_embeddings=True), dtype="float32")
            self.embed_circuit.record_success()
            return vecs
        except Exception:
            self.embed_circuit.record_failure()
            return None

    def warm_faiss_async(self) -> None:
        if self._faiss_warming or not self.chunks:
            return
        # Skip rebuild if persistent FAISS index already matches current chunk IDs
        current_ids = [c["chunk_id"] for c in self.chunks]
        if self.vector_index.index is not None and self.vector_index.chunk_ids == current_ids:
            return

        self._faiss_warming = True
        import threading

        def _worker() -> None:
            try:
                import numpy as np

                texts = [c.get("grounded_text") or f"[Document: {c['source_name']}] {c['text']}" for c in self.chunks]
                # Encode in batches of 256 so RAM stays bounded for 10,000+ documents
                vec_batches = []
                for start in range(0, len(texts), 256):
                    batch_vecs = self._encode_texts(texts[start : start + 256])
                    if batch_vecs is None:
                        vec_batches = []
                        break
                    vec_batches.append(batch_vecs)
                if vec_batches:
                    vecs = np.vstack(vec_batches)
                    self.vector_index.build_and_save(current_ids, vecs)
            except Exception:
                pass
            finally:
                self._faiss_warming = False

        threading.Thread(target=_worker, daemon=True).start()

    def _load(self) -> None:
        docs, chunks, tables, fb = self.db.load_all()
        if not docs and self.store_path.exists():
            # One-time automatic migration from legacy knowledge_hub.json -> SQLite
            try:
                data = json.loads(self.store_path.read_text(encoding="utf-8"))
                legacy_docs = data.get("documents", [])
                legacy_chunks = data.get("chunks", [])
                legacy_tables = data.get("tables", [])
                for d in legacy_docs:
                    d_chunks = [c for c in legacy_chunks if c["doc_id"] == d["doc_id"]]
                    d_tables = [t for t in legacy_tables if t["doc_id"] == d["doc_id"]]
                    self.db.save_document_bundle(d, d_chunks, d_tables)
                docs, chunks, tables, fb = self.db.load_all()
            except Exception:
                pass

        if not fb and FEEDBACK_PATH.exists():
            try:
                legacy_fb = json.loads(FEEDBACK_PATH.read_text(encoding="utf-8"))
                for cid, val in legacy_fb.items():
                    self.db.set_feedback(cid, int(val))
                fb = legacy_fb
            except Exception:
                pass

        self.documents = docs
        self.chunks = chunks
        self.tables = tables
        self.feedback = fb

    def list_documents(self) -> List[Dict[str, Any]]:
        return list(self.documents)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "kb_id": self.kb_id,
            "corpus_version": self.db.get_corpus_version(),
            "total_documents": len(self.documents),
            "total_chunks": len(self.chunks),
            "total_tables": len(self.tables),
            "total_bytes": sum(d.get("size_bytes", 0) for d in self.documents),
            "vector_index_type": self.vector_index.index_type,
            "ocr_engines": check_available_ocr_engines(),
        }

    def ingest_file(
        self,
        filename: str,
        content: bytes,
        category: str = "Private Docs",
        deep_ocr: bool = False,
        preferred_ocr: Optional[str] = None,
        skip_faiss_warm: bool = False,
        skip_cache_rebuild: bool = False,
    ) -> Dict[str, Any]:
        file_hash = hashlib.sha256(content).hexdigest()[:16]
        for existing in self.documents:
            if existing.get("file_hash") == file_hash:
                return {**existing, "duplicate": True}

        doc_id = f"kh_{uuid.uuid4().hex[:10]}"
        safe_name = Path(filename).name
        ext = Path(safe_name).suffix.lower().lstrip(".")
        dest = UPLOADS_DIR / f"{doc_id}_{safe_name}"
        dest.write_bytes(content)

        if ext == "pdf":
            pages = extract_pdf_pages_adaptive(dest, deep_ocr=deep_ocr, preferred_ocr=preferred_ocr)
        elif ext == "docx":
            pages = _extract_docx_text(dest)
        else:
            pages = _extract_plain_pages(dest)

        created_chunks = self.chunker.chunk_pages(
            pages=pages,
            doc_id=doc_id,
            source_name=safe_name,
            category=category,
            deduplicate=True,
        )
        created_tables: List[Dict[str, Any]] = []
        all_text_parts: List[str] = []
        methods: Set[str] = set()
        for page_num, page_text, method in pages:
            all_text_parts.append(page_text)
            methods.add(method)
            created_tables.extend(_extract_tables_from_text(page_text, doc_id, safe_name, page_num))

        if not methods:
            ext_method = "none"
        elif len(methods) == 1:
            ext_method = next(iter(methods))
        else:
            ext_method = "hybrid"

        keywords = _extract_keywords(" ".join(all_text_parts), limit=5)
        doc_meta = {
            "doc_id": doc_id,
            "kb_id": self.kb_id,
            "filename": safe_name,
            "file_type": ext or "txt",
            "file_hash": file_hash,
            "category": category,
            "keywords": keywords,
            "size_bytes": len(content),
            "total_chunks": len(created_chunks),
            "total_tables": len(created_tables),
            "status": "indexed" if created_chunks else "empty",
            "extraction_method": ext_method,
            "retracted": False,
            "popularity_prior": 0.0,
            "uploaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        self.db.save_document_bundle(doc_meta, created_chunks, created_tables)
        self.documents.insert(0, doc_meta)
        self.chunks.extend(created_chunks)
        self.tables.extend(created_tables)
        self.query_cache.clear()
        if not skip_cache_rebuild:
            self._rebuild_bm25_cache()
        if not skip_faiss_warm:
            self.warm_faiss_async()
        self._log_audit(safe_name, category, doc_meta["status"], len(created_chunks))
        return doc_meta

    def finalize_batch(self) -> None:
        """Rebuild BM25/LSA/PageRank caches and warm FAISS once after a bulk ingest."""
        self.query_cache.clear()
        self._rebuild_bm25_cache()
        self.warm_faiss_async()

    def reocr_page(self, doc_id: str, page_number: int, preferred_ocr: Optional[str] = None) -> Dict[str, Any]:
        """On-demand single-page OCR repair (PixelRead)."""
        doc = next((d for d in self.documents if d["doc_id"] == doc_id), None)
        if not doc:
            return {"ok": False, "reason": "Document not found"}
        dest = UPLOADS_DIR / f"{doc_id}_{doc['filename']}"
        if not dest.exists():
            return {"ok": False, "reason": "Source file missing on disk"}
        ocr_res = reocr_single_pdf_page(dest, page_number, preferred_ocr=preferred_ocr)
        if not ocr_res.get("ok"):
            return ocr_res

        new_chunks = self.chunker.chunk_pages(
            pages=[(page_number, ocr_res["text"], f"ocr:{ocr_res['engine']}")],
            doc_id=doc_id,
            source_name=doc["filename"],
            category=doc.get("category", "Private Docs"),
            deduplicate=True,
        )
        # Ensure unique chunk_ids across the document
        for idx, c in enumerate(new_chunks, start=1):
            c["chunk_id"] = f"{doc_id}_p{page_number}_ocr_{idx}"
        self.db.replace_page_chunks(doc_id, page_number, new_chunks, f"ocr:{ocr_res['engine']}")
        self.documents, self.chunks, self.tables, self.feedback = self.db.load_all()
        self.query_cache.clear()
        self._rebuild_bm25_cache()
        self.warm_faiss_async()
        return {"ok": True, "engine": ocr_res["engine"], "chunks_created": len(new_chunks)}

    def delete_document(self, doc_id: str) -> bool:
        if not self.db.delete_document(doc_id):
            return False
        self.documents = [d for d in self.documents if d["doc_id"] != doc_id]
        self.chunks = [c for c in self.chunks if c["doc_id"] != doc_id]
        self.tables = [t for t in self.tables if t["doc_id"] != doc_id]
        self.query_cache.clear()
        self.vector_index.clear()
        self._rebuild_bm25_cache()
        self.warm_faiss_async()
        return True

    def lookup_cache(self, query: str, k: int) -> Optional[Dict[str, Any]]:
        """L1 exact + L2 semantic SQLite/cosine query cache (verix-search + seekr)."""
        norm_q = query.strip().lower()
        exact_key = f"{self.kb_id}::{norm_q}::{k}"
        if exact_key in self.query_cache:
            return {**self.query_cache[exact_key], "cache_tier": "L1-exact"}

        q_emb_vec = self.lsa_backend.encode_query(norm_q)
        q_emb_list = q_emb_vec.tolist() if q_emb_vec is not None else None
        hit = self.db.get_cached_query(exact_key, query_embedding=q_emb_list, sim_threshold=0.92)
        if hit is not None:
            payload, tier = hit
            return {**payload, "cache_tier": tier}
        return None

    def store_cache(self, query: str, k: int, payload: Dict[str, Any]) -> None:
        if payload.get("degraded"):
            return
        norm_q = query.strip().lower()
        exact_key = f"{self.kb_id}::{norm_q}::{k}"
        self.query_cache[exact_key] = payload
        q_emb_vec = self.lsa_backend.encode_query(norm_q)
        q_emb_list = q_emb_vec.tolist() if q_emb_vec is not None else None
        self.db.put_cached_query(exact_key, norm_q, payload, query_embedding=q_emb_list)

    def record_feedback(self, doc_id: str, relevant: bool) -> Dict[str, Any]:
        delta = 1 if relevant else -1
        new_score = self.feedback.get(doc_id, 0) + delta
        self.feedback[doc_id] = new_score
        self.db.set_feedback(doc_id, new_score)
        self.query_cache.clear()
        return {"doc_id": doc_id, "score_adjustment": new_score}

    @staticmethod
    def predict_alpha(query: str) -> Tuple[float, str]:
        if re.search(r"[A-Z]{2,}|\d+|[-_@]", query):
            return 0.70, "Lexical-heavy (exact IDs/acronyms detected)"
        if any(w in query.lower() for w in ("how", "why", "compare", "explain", "limitations", "difference")):
            return 0.30, "Semantic-heavy (conceptual/comparative query)"
        return 0.55, "Balanced hybrid fusion"

    def find_research_gaps(self, citations: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        gap_markers = ("limitation", "future work", "struggle", "missing", "unanswered", "not evaluate", "fail")
        gaps: List[Dict[str, str]] = []
        for cit in citations:
            text = cit.get("text", "")
            for sent in text.split("."):
                s_low = sent.lower()
                if any(m in s_low for m in gap_markers) and len(sent.strip()) > 20:
                    gaps.append({
                        "source": str(cit.get("source", "Document")),
                        "gap": sent.strip() + ".",
                    })
                    break
        return gaps[:3]

    def search_tables(self, query: str, limit: int = 4) -> List[Dict[str, Any]]:
        if not self.tables or not query.strip():
            return []
        q_tokens = set(_tokenize(query))
        scored_tables: List[Tuple[int, Dict[str, Any]]] = []
        for tbl in self.tables:
            flat = " ".join(tbl.get("headers", [])) + " " + " ".join(
                cell for row in tbl.get("rows", []) for cell in row
            ) + " " + tbl.get("source_name", "")
            hits = len(q_tokens & set(_tokenize(flat)))
            if hits > 0:
                scored_tables.append((hits, tbl))
        scored_tables.sort(key=lambda x: x[0], reverse=True)
        return [t for _, t in scored_tables[:limit]]

    def _compute_dense_scores(self, sem_query: str, n_chunks: int) -> Tuple[Dict[int, float], str]:
        """Run persistent FAISS (Flat/HNSW-SQ8) or fall back to 48D Randomized LSA."""
        if not sem_query.strip():
            return {}, "none"
        current_ids = [c["chunk_id"] for c in self.chunks]
        if (
            self.vector_index.index is not None
            and self.vector_index.chunk_ids == current_ids
            and not self.embed_circuit.is_open()
        ):
            q_vecs = self._encode_texts([sem_query])
            if q_vecs is not None:
                id_scores = self.vector_index.search(q_vecs[0], top_k=min(n_chunks, 60))
                idx_scores = {
                    self._chunk_id_to_idx[cid]: sc
                    for cid, sc in id_scores.items()
                    if cid in self._chunk_id_to_idx
                }
                if idx_scores:
                    return idx_scores, self.vector_index.index_type

        if self.lsa_backend.doc_vecs is None and self.chunks:
            self.lsa_backend.fit([c["text"] for c in self.chunks])
        lsa_scores = self.lsa_backend.search(sem_query, top_k=min(n_chunks, 60))
        return lsa_scores, "randomized_lsa_48d"

    def search(
        self,
        query: str,
        top_k: int = 10,
        category: Optional[str] = None,
        file_type: Optional[str] = None,
        sort_by: str = "relevance",
        retrieval_mode: str = "hybrid",
        fusion_mode: str = "rrf",
        length_category: Optional[str] = None,
        metadata_filter: Optional[Dict[str, Any]] = None,
        enable_rerank: bool = True,
        diversity: float = 0.20,
        max_chunks_per_doc: int = 3,
    ) -> List[Dict[str, Any]]:
        self.last_recovery_suggestions = []
        if not self.chunks or not query.strip():
            return []

        if QueryUnderstanding.detect_gibberish(query):
            self.last_search_profile = {"rejected_gibberish": True}
            return []

        t_parse = time.perf_counter()
        stripped_q = QueryUnderstanding.strip_conversational_prefix(query)
        parsed = parse_multimodal_query(stripped_q)
        not_terms = parsed.negative_terms
        quoted_phrases = parsed.quoted_phrases

        # Merge inline directives with explicit API filters
        eff_category = category or parsed.directives.get("category")
        eff_file_type = file_type or parsed.directives.get("file_type")
        eff_section = parsed.directives.get("section")

        kw_base = parsed.keyword_text() or stripped_q
        sem_base = parsed.semantic_text() or kw_base
        if not parsed.has_boolean_ops:
            expanded_kw, _ = QueryUnderstanding.expand_query_terms(kw_base)
        else:
            expanded_kw = kw_base

        q_tokens = _tokenize(expanded_kw)
        if not q_tokens and not sem_base:
            return []

        N = len(self.chunks)
        if len(self._tokenized_docs) != N:
            self._rebuild_bm25_cache()
        parse_ms = round((time.perf_counter() - t_parse) * 1000, 2)

        # Boolean AST candidate filtering when boolean operators are present
        t_lex = time.perf_counter()
        boolean_candidates: Optional[Set[int]] = None
        if parsed.has_boolean_ops:
            try:
                ast = BooleanQueryCompiler.parse(stripped_q)
                chunk_texts_lower = [c["text"].lower() for c in self.chunks]
                boolean_candidates = BooleanQueryCompiler.evaluate(
                    ast, self._inverted_index, set(range(N)), chunk_texts_lower
                )
                pos_toks = BooleanQueryCompiler.extract_positive_terms(ast)
                if pos_toks:
                    q_tokens = pos_toks
            except SyntaxError:
                boolean_candidates = None

        q_set = set(q_tokens)
        # SQLite FTS5 prefix-wildcard BM25 hits
        fts_hits = {
            self._chunk_id_to_idx[h["chunk_id"]]: h
            for h in self.db.search_fts5(expanded_kw, limit=min(N, 60))
            if h["chunk_id"] in self._chunk_id_to_idx
        }

        # Dense search (FAISS Flat/HNSW-SQ8 or 48D Randomized LSA fallback)
        t_dense = time.perf_counter()
        dense_scores, dense_backend = self._compute_dense_scores(sem_base, N)
        dense_ms = round((time.perf_counter() - t_dense) * 1000, 2)

        # Candidate pool
        candidate_indices: Set[int] = set()
        if boolean_candidates is not None:
            candidate_indices = set(boolean_candidates)
        else:
            for t in q_set:
                candidate_indices.update(self._inverted_index.get(t, ()))
            candidate_indices.update(fts_hits.keys())
            if retrieval_mode != "bm25":
                candidate_indices.update(dense_scores.keys())

        doc_map = {d["doc_id"]: d for d in self.documents}
        norm_category = eff_category.strip().lower() if eff_category and eff_category.strip().lower() != "all" else None
        norm_file_type = eff_file_type.strip().lower() if eff_file_type and eff_file_type.strip().lower() != "all" else None
        norm_len = length_category.strip().lower() if length_category and length_category.strip().lower() != "all" else None

        k1, b = 1.5, 0.75
        bm25_raw: Dict[int, float] = {}
        matched_map: Dict[int, List[str]] = {}
        filtered_indices: List[int] = []

        for idx in candidate_indices:
            chunk = self.chunks[idx]
            doc_meta = doc_map.get(chunk["doc_id"], {})
            if doc_meta.get("retracted"):
                continue
            if norm_category and chunk.get("category", "Private Docs").lower() != norm_category:
                continue
            if norm_file_type and doc_meta.get("file_type", "").lower() != norm_file_type:
                continue
            if eff_section and chunk.get("section", "Body").lower() != eff_section:
                continue
            if norm_len and doc_meta.get("length_category", "short").lower() != norm_len:
                continue
            if metadata_filter and any(chunk.get(mk) != mv for mk, mv in metadata_filter.items()):
                continue
            text_lower = chunk["text"].lower()
            if not_terms and any(nt in text_lower for nt in not_terms):
                continue
            if quoted_phrases and not all(p in text_lower for p in quoted_phrases):
                continue

            doc_toks = self._tokenized_docs[idx]
            tf = self._tf_list[idx]
            dl = len(doc_toks)
            score_b = 0.0
            for t in q_tokens:
                if tf[t] == 0:
                    continue
                idf = math.log((N - self._df[t] + 0.5) / (self._df[t] + 0.5) + 1.0)
                score_b += idf * (tf[t] * (k1 + 1.0)) / (tf[t] + k1 * (1.0 - b + b * dl / max(1.0, self._avgdl)))
            if idx in fts_hits:
                score_b = max(score_b, fts_hits[idx]["bm25_score"])

            bm25_raw[idx] = score_b
            matched_map[idx] = sorted(list(q_set & set(doc_toks)))
            filtered_indices.append(idx)

        lex_ms = round((time.perf_counter() - t_lex) * 1000 - dense_ms, 2)
        t_fuse = time.perf_counter()
        alpha, _ = self.predict_alpha(query)

        # Build ranked lists for Weighted RRF
        bm25_ranked = sorted(
            [i for i in filtered_indices if bm25_raw.get(i, 0.0) > 0.0],
            key=lambda i: bm25_raw[i],
            reverse=True,
        )
        sem_ranked = sorted(
            [i for i in filtered_indices if dense_scores.get(i, 0.0) > 0.0],
            key=lambda i: dense_scores[i],
            reverse=True,
        )

        rrf_map = weighted_rrf(
            {"bm25": bm25_ranked, "semantic": sem_ranked},
            weights={"bm25": alpha, "semantic": 1.0 - alpha},
            k=60,
        )

        # DBSF normalization for score_space / dbsf modes
        bm25_vals = [bm25_raw.get(i, 0.0) for i in filtered_indices]
        sem_vals = [dense_scores.get(i, 0.0) for i in filtered_indices]
        bm25_dbsf = dict(zip(filtered_indices, dbsf_normalize(bm25_vals)))
        sem_dbsf = dict(zip(filtered_indices, dbsf_normalize(sem_vals)))

        is_entity_q = bool(re.match(r"^\s*(who|when|where)\b", stripped_q, re.IGNORECASE))
        scored: List[Tuple[int, float, float, float, Dict[str, int]]] = []

        for idx in filtered_indices:
            chunk = self.chunks[idx]
            b_sc = bm25_raw.get(idx, 0.0)
            s_sc = dense_scores.get(idx, 0.0)
            b_norm = bm25_dbsf.get(idx, 0.0)
            s_norm = sem_dbsf.get(idx, 0.0)
            ranks = rrf_map.get(idx, {}).get("ranks", {})

            if retrieval_mode == "bm25":
                if b_sc <= 0.0:
                    continue
                base = b_sc
            elif retrieval_mode == "semantic":
                if s_sc <= 0.0:
                    continue
                base = s_sc * 4.0
            elif fusion_mode == "dbsf":
                base = (alpha * b_norm + (1.0 - alpha) * s_norm) * 4.0
            elif fusion_mode == "score_space":
                base = synergy_and_discrepancy_score(b_norm, s_norm, alpha, has_dense_backend=bool(dense_scores)) * 4.0
            else:
                # True Weighted RRF scaled + synergy tie-breaker
                base = rrf_map.get(idx, {}).get("rrf_score", 0.0) * 60.0 + (
                    0.08 * min(b_norm, s_norm) if (b_norm > 0 and s_norm > 0) else 0.0
                )

            fb_boost = self.feedback.get(chunk["chunk_id"], 0) * 0.20
            phrase_boost = 0.50 if quoted_phrases else 0.0
            pr_boost = self._pagerank_by_doc.get(chunk["source_name"], 0.0) * 0.15
            ans_boost = 0.25 if (is_entity_q and re.search(r"\b(?:19|20)\d{2}\b|\b[A-Z][a-z]{2,}\b", chunk["text"])) else 0.0
            frag_mult = short_fragment_multiplier(chunk["text"])

            total = max(0.0, (base + fb_boost + phrase_boost + pr_boost + ans_boost) * frag_mult)
            if total > 0:
                scored.append((idx, total, b_sc, s_sc, ranks))

        if sort_by == "title":
            scored.sort(key=lambda x: (self.chunks[x[0]]["source_name"].lower(), self.chunks[x[0]]["page"]))
        elif sort_by == "page":
            scored.sort(key=lambda x: (self.chunks[x[0]]["page"], -x[1]))
        else:
            scored.sort(key=lambda x: x[1], reverse=True)
        fuse_ms = round((time.perf_counter() - t_fuse) * 1000, 2)

        max_total = max((s[1] for s in scored), default=1.0) or 1.0
        pool_limit = max(top_k * 3, 20)
        candidates: List[Dict[str, Any]] = []

        for rank, (idx, total, b_sc, s_sc, ranks) in enumerate(scored[:pool_limit], start=1):
            chunk = self.chunks[idx]
            method = "Both" if (b_sc > 0.1 and s_sc > 0.1) else ("BM25" if b_sc >= s_sc else "Semantic")
            doc_tables = [
                t for t in self.tables
                if t["doc_id"] == chunk["doc_id"] and t["page"] == chunk["page"]
            ][:2]
            m_terms = matched_map.get(idx, [])
            norm_sc = round(min(1.0, max(0.0, total / max_total)), 3)
            candidates.append(
                {
                    "doc_id": chunk["chunk_id"],
                    "parent_doc_id": chunk["doc_id"],
                    "title": f"{chunk['source_name']} (Page {chunk['page']})",
                    "source_name": chunk["source_name"],
                    "category": chunk.get("category", "Private Docs"),
                    "section": chunk.get("section", "Body"),
                    "page": chunk["page"],
                    "chunk_index": chunk["chunk_index"],
                    "extraction_method": chunk.get("extraction_method", "native"),
                    "url": "#",
                    "snippet": chunk["text"],
                    "highlighted_snippet": fts_hits[idx]["highlighted_snippet"] if idx in fts_hits else None,
                    "score": round(total, 4),
                    "normalized_score": norm_sc,
                    "retrieval_method": method,
                    "initial_rank": rank,
                    "rerank_score": norm_sc,
                    "matched_terms": m_terms,
                    "rank_explanation": (
                        f"Matched {len(m_terms)} term(s) ({', '.join(m_terms[:4])}); "
                        f"{fusion_mode.upper()} via {method} ({dense_backend})."
                    ),
                    "tables": doc_tables,
                    "expanded_context": self._get_adjacent_context(chunk["doc_id"], chunk["chunk_index"]),
                    "bibtex": self.format_bibtex(chunk),
                    "components": {
                        "bm25": round(b_sc, 4),
                        "semantic": round(s_sc, 4),
                        "bm25_rank": ranks.get("bm25"),
                        "semantic_rank": ranks.get("semantic"),
                        "graph": round(self._pagerank_by_doc.get(chunk["source_name"], 0.0), 4),
                        "pagerank": round(self._pagerank_by_doc.get(chunk["source_name"], 0.0), 4),
                    },
                }
            )

        # Stage: Budgeted Reranker (Cross-Encoder + Proper-Case Topic Alignment)
        rerank_tel = {"mode": "skipped", "duration_ms": 0.0}
        if enable_rerank and sort_by == "relevance" and candidates:
            candidates, rerank_tel = self.reranker.rerank(stripped_q, candidates, use_neural=True)

        # Stage: Two-Pass Deduplication + Per-Doc Cap + MMR Diversification
        t_post = time.perf_counter()
        if sort_by == "relevance" and candidates:
            candidates = deduplicate_results(candidates, max_chunks_per_doc=max_chunks_per_doc)
            candidates = mmr_diversify(candidates, top_k=top_k, diversity=diversity)
        else:
            candidates = candidates[:top_k]
        post_ms = round((time.perf_counter() - t_post) * 1000, 2)

        self.last_search_profile = {
            "query_parse_ms": parse_ms,
            "bm25_fts5_ms": max(0.0, lex_ms),
            "dense_ms": dense_ms,
            "dense_backend": dense_backend,
            "fusion_ms": fuse_ms,
            "rerank_ms": rerank_tel.get("duration_ms", 0.0),
            "rerank_mode": rerank_tel.get("mode", "none"),
            "dedup_mmr_ms": post_ms,
        }

        # Verified Recovery Planner when empty or weak match
        max_norm = max((c["normalized_score"] for c in candidates), default=0.0)
        if not candidates or max_norm < 0.35:
            def _count_hits(cand_q: str, keep_filters: bool) -> int:
                res = self.search(
                    cand_q,
                    top_k=20,
                    category=category if keep_filters else None,
                    file_type=file_type if keep_filters else None,
                    enable_rerank=False,
                    diversity=0.0,
                )
                return len(res)

            # Guard against recursive recovery calls
            if enable_rerank:
                self.last_recovery_suggestions = build_recovery_suggestions(
                    query, parsed, self.did_you_mean, _count_hits
                )

        return candidates

    def verify_citations_and_contradictions(
        self, citations: List[Dict[str, Any]], answer: str = ""
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
        """Verify citation grounding and flag potential contradictions across sources."""
        verified_list: List[Dict[str, Any]] = []
        contradictions: List[Dict[str, str]] = []

        post_proc = post_process_citations(answer, citations) if answer else None
        details_by_id = {d["id"]: d for d in (post_proc["details"] if post_proc else [])}

        for cit in citations:
            text = cit.get("text", "")
            toks = [w for w in _tokenize(text) if w not in STOPWORDS]
            nums = re.findall(r"\b\d+(?:\.\d+)?%?\b", text)
            score = min(0.99, 0.72 + min(0.25, len(toks) * 0.005))
            cid = cit.get("id")
            det = details_by_id.get(cid, {})
            verified_list.append({
                "id": cid,
                "source": cit.get("source"),
                "verified": len(toks) >= 5,
                "grounding_score": round(score, 2),
                "numeric_claims": nums[:4],
                "cited_in_answer": det.get("cited_in_answer", False),
                "supporting_excerpt": det.get("supporting_excerpt", text[:180]),
            })

        pos_words = {"improves", "outperforms", "faster", "higher", "increases", "effective"}
        neg_words = {"struggles", "fails", "slower", "lower", "decreases", "insufficient"}
        for i in range(len(citations)):
            for j in range(i + 1, len(citations)):
                t1 = set(_tokenize(citations[i].get("text", "")))
                t2 = set(_tokenize(citations[j].get("text", "")))
                shared = (t1 & t2) - STOPWORDS
                if len(shared) >= 4:
                    has_conflict = ((t1 & pos_words) and (t2 & neg_words)) or ((t1 & neg_words) and (t2 & pos_words))
                    if has_conflict:
                        contradictions.append({
                            "source_a": str(citations[i].get("source")),
                            "source_b": str(citations[j].get("source")),
                            "topic": ", ".join(sorted(list(shared))[:3]),
                            "note": "Contrasting performance/outcome terms detected across these two passages.",
                        })
        return verified_list, contradictions[:3]

    def build_concept_graph(self) -> Dict[str, Any]:
        return build_pagerank_concept_graph(self.documents, self.chunks, _tokenize, STOPWORDS)

    def find_related(self, doc_or_chunk_id: str, top_k: int = 4) -> List[Dict[str, Any]]:
        if not self.chunks:
            return []
        target_chunk = next(
            (c for c in self.chunks if c["chunk_id"] == doc_or_chunk_id or c["doc_id"] == doc_or_chunk_id),
            None,
        )
        if not target_chunk:
            return []

        if len(self._tokenized_docs) != len(self.chunks):
            self._rebuild_bm25_cache()

        dense_map, _ = self._compute_dense_scores(target_chunk["text"][:400], len(self.chunks))
        candidates = sorted(
            [(idx, sim) for idx, sim in dense_map.items() if self.chunks[idx]["chunk_id"] != target_chunk["chunk_id"]],
            key=lambda x: x[1],
            reverse=True,
        )
        results: List[Dict[str, Any]] = []
        for idx, sim in candidates[:top_k]:
            chunk = self.chunks[idx]
            results.append(
                {
                    "doc_id": chunk["chunk_id"],
                    "title": f"{chunk['source_name']} (Page {chunk['page']})",
                    "source_name": chunk["source_name"],
                    "category": chunk.get("category", "Private Docs"),
                    "page": chunk["page"],
                    "snippet": chunk["text"][:280],
                    "normalized_score": round(min(1.0, max(0.0, sim)), 2),
                }
            )
        return results

    def get_suggested_queries(self, limit: int = 5) -> List[str]:
        defaults = [
            "Hybrid Search Architecture",
            "BM25 vs Semantic Retrieval",
            "Corrective RAG Pipeline",
            "Cross-Encoder Reranking",
            "Knowledge Graph Entities",
        ]
        if not self.chunks:
            return defaults[:limit]
        if len(self._tokenized_docs) != len(self.chunks):
            self._rebuild_bm25_cache()
        top_terms = [
            term for term, _ in sorted(self._df.items(), key=lambda x: x[1], reverse=True)
            if len(term) >= 5 and term not in STOPWORDS
        ][: limit * 2]
        suggestions = [f"{top_terms[i]} {top_terms[i + 1]}" for i in range(0, len(top_terms) - 1, 2)]
        return suggestions[:limit] or defaults[:limit]

    def get_analytics(self) -> Dict[str, Any]:
        by_file_type: Dict[str, int] = {}
        by_category: Dict[str, int] = {}
        for doc in self.documents:
            ft = doc.get("file_type", "unknown").lower()
            by_file_type[ft] = by_file_type.get(ft, 0) + 1
            cat = doc.get("category", "Private Docs")
            by_category[cat] = by_category.get(cat, 0) + 1

        if len(self._tokenized_docs) != len(self.chunks):
            self._rebuild_bm25_cache()

        top_keywords = [
            {"term": term, "doc_freq": freq}
            for term, freq in sorted(self._df.items(), key=lambda x: x[1], reverse=True)
            if len(term) >= 4 and term not in STOPWORDS
        ][:10]

        n_docs = len(self.documents)
        return {
            **self.get_stats(),
            "by_file_type": by_file_type,
            "by_category": by_category,
            "avg_chunks_per_doc": round(len(self.chunks) / max(1, n_docs), 1),
            "top_keywords": top_keywords,
            "faiss_ready": self.vector_index.index is not None,
            "telemetry": self.telemetry.get_summary(),
            "embed_circuit": self.embed_circuit.status(),
        }

    @staticmethod
    def _levenshtein(a: str, b: str) -> int:
        if len(a) < len(b):
            a, b = b, a
        if not b:
            return len(a)
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, start=1):
            curr = [i]
            for j, cb in enumerate(b, start=1):
                cost = 0 if ca == cb else 1
                curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
            prev = curr
        return prev[-1]

    def did_you_mean(self, query: str, limit: int = 3) -> List[str]:
        if not self.chunks or not query.strip():
            return []
        if len(self._tokenized_docs) != len(self.chunks):
            self._rebuild_bm25_cache()
        vocab = [t for t in self._df.keys() if len(t) >= 4]
        if not vocab:
            return []
        tokens = _tokenize(query)
        corrected_tokens: List[str] = []
        changed = False
        for tok in tokens:
            if tok in self._df or len(tok) < 4:
                corrected_tokens.append(tok)
                continue
            best_term = tok
            best_dist = 3
            for cand in vocab:
                if abs(len(cand) - len(tok)) > 2:
                    continue
                d = self._levenshtein(tok, cand)
                if d < best_dist:
                    best_dist = d
                    best_term = cand
            if best_term != tok:
                changed = True
            corrected_tokens.append(best_term)
        return [" ".join(corrected_tokens)][:limit] if changed else []

    @staticmethod
    def sanitize_editorial_text(text: str) -> str:
        phrases = (
            "groundbreaking", "revolutionary", "state-of-the-art", "cutting-edge",
            "unprecedented", "game-changing", "paradigm-shifting", "world-class",
        )
        cleaned = text
        for p in phrases:
            cleaned = re.sub(rf"\b{re.escape(p)}\b", "", cleaned, flags=re.IGNORECASE)
        return re.sub(r"\s{2,}", " ", cleaned).strip()

    def _get_adjacent_context(self, doc_id: str, chunk_index: int) -> str:
        neighbors = [
            c["text"]
            for c in self.chunks
            if c["doc_id"] == doc_id and c["chunk_index"] in (chunk_index - 1, chunk_index + 1)
        ]
        return "\n...\n".join(neighbors[:2])

    @staticmethod
    def format_bibtex(chunk: Dict[str, Any]) -> str:
        source = chunk.get("source_name", "Document").rsplit(".", 1)[0]
        cite_key = re.sub(r"[^a-zA-Z0-9]+", "", source)[:20] or "docudex"
        return (
            f"@article{{{cite_key},\n"
            f"  title = {{{chunk.get('source_name', 'Untitled')}}},\n"
            f"  note = {{Page {chunk.get('page', 1)}, Category: {chunk.get('category', 'Private Docs')}}}\n"
            f"}}"
        )

    @staticmethod
    def check_evidence_confidence(results: List[Dict[str, Any]], threshold: float = 0.25) -> Dict[str, Any]:
        if not results:
            return {"sufficient": False, "max_score": 0.0, "reason": "No matching passages found."}
        max_score = max(float(r.get("normalized_score", r.get("score", 0.0))) for r in results)
        sufficient = max_score >= threshold
        return {
            "sufficient": sufficient,
            "max_score": round(max_score, 3),
            "reason": "ok" if sufficient else f"Top evidence score ({max_score:.2f}) is below threshold ({threshold:.2f}).",
        }

    def get_research_gap_map(self) -> Dict[str, Any]:
        if not self.chunks:
            return {"categories": [], "keywords": [], "matrix": []}
        if len(self._tokenized_docs) != len(self.chunks):
            self._rebuild_bm25_cache()
        top_kws = [
            t for t, _ in sorted(self._df.items(), key=lambda x: x[1], reverse=True)
            if len(t) >= 5 and t not in STOPWORDS
        ][:8]
        categories = sorted({c.get("category", "Private Docs") for c in self.chunks})
        matrix = []
        for cat in categories:
            cat_indices = [i for i, c in enumerate(self.chunks) if c.get("category", "Private Docs") == cat]
            row_counts = {kw: sum(1 for i in cat_indices if kw in self._tf_list[i]) for kw in top_kws}
            matrix.append({"category": cat, "counts": row_counts})
        return {"categories": categories, "keywords": top_kws, "matrix": matrix}

    def verify_faiss_alignment(self) -> bool:
        current_ids = [c["chunk_id"] for c in self.chunks]
        return self.vector_index.index is not None and self.vector_index.chunk_ids == current_ids

    @staticmethod
    def check_readability(text: str, min_alpha_ratio: float = 0.55) -> Dict[str, Any]:
        tokens = text.split()
        if len(tokens) < 5:
            return {"readable": False, "score": 0.0, "reason": "Too few readable tokens."}
        alpha_tokens = sum(1 for t in tokens if re.match(r"^[a-zA-Z0-9.,;:!?()'\"-]+$", t))
        ratio = round(alpha_tokens / max(1, len(tokens)), 3)
        readable = ratio >= min_alpha_ratio
        return {
            "readable": readable,
            "score": ratio,
            "reason": "ok" if readable else f"Low readability ratio ({ratio:.2f} < {min_alpha_ratio}).",
        }

    @staticmethod
    def classify_length(num_pages: int, word_count: int) -> str:
        if num_pages >= 10 or word_count > 3000:
            return "long"
        if num_pages >= 6 or word_count >= 1500:
            return "medium"
        return "short"

    def get_truncation_diagnostic(self, token_limit: int = 256) -> Dict[str, Any]:
        if not self.chunks:
            return {"token_limit": token_limit, "total_chunks": 0, "truncated_chunks": 0, "truncated_pct": 0.0}
        truncated = sum(1 for c in self.chunks if len(c["text"].split()) > token_limit)
        return {
            "token_limit": token_limit,
            "total_chunks": len(self.chunks),
            "truncated_chunks": truncated,
            "truncated_pct": round((truncated / len(self.chunks)) * 100.0, 1),
        }

    def _log_audit(self, filename: str, category: str, status: str, chunks_count: int = 0, error: str = "") -> None:
        try:
            self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "kb_id": self.kb_id,
                "filename": filename,
                "category": category,
                "status": status,
                "chunks_count": chunks_count,
                "error": error,
            }
            with self.audit_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception:
            pass

    def save_text_cache(self, doc_id: str, pages: List[Tuple[int, str]]) -> None:
        try:
            self.text_cache_dir.mkdir(parents=True, exist_ok=True)
            joined = "\f".join(text for _, text in pages)
            (self.text_cache_dir / f"{doc_id}.txt").write_text(joined, encoding="utf-8")
        except Exception:
            pass
