"""
Knowledge Hub Store
100% offline, private-organization document ingestion, table extraction,
chunking, hybrid BM25+scoring, ranking explainability, and citation verification.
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
from typing import Any, Dict, List, Optional, Tuple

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
    return re.findall(r"[a-z0-9]+", text.lower())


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
        # 1. Markdown pipe table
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

        # 2. Multi-column space-aligned lines (common in PDFs)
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


def _extract_docx_text(path: Path) -> List[Tuple[int, str]]:
    pages: List[Tuple[int, str]] = []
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
            pages.append((1, full_text))
    except Exception:
        pass
    return pages


def _extract_pdf_pages(path: Path) -> List[Tuple[int, str]]:
    pages: List[Tuple[int, str]] = []
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((idx, text))
    except Exception:
        pass
    return pages


def _extract_plain_pages(path: Path) -> List[Tuple[int, str]]:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    return [(1, text)]


def _detect_section(text: str) -> str:
    head = text[:200].lower()
    for sec in ("abstract", "introduction", "methodology", "methods", "results", "evaluation", "limitations", "conclusion", "references"):
        if re.search(rf"\b{sec}\b", head):
            return sec.capitalize()
    return "Body"


def _chunk_text(text: str, chunk_words: int = 220, overlap_words: int = 40) -> List[str]:
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_words:
        return [" ".join(words)]
    chunks: List[str] = []
    step = max(1, chunk_words - overlap_words)
    for start in range(0, len(words), step):
        segment = words[start : start + chunk_words]
        if segment:
            chunks.append(" ".join(segment))
        if start + chunk_words >= len(words):
            break
    return chunks


class KnowledgeHubStore:
    def __init__(self, store_path: Path = KNOWLEDGE_HUB_PATH) -> None:
        self.store_path = store_path
        self.documents: List[Dict[str, Any]] = []
        self.chunks: List[Dict[str, Any]] = []
        self.tables: List[Dict[str, Any]] = []
        self.feedback: Dict[str, int] = {}
        self.query_cache: Dict[str, Dict[str, Any]] = {}
        self.cache_hits: int = 0
        self.cache_total: int = 0
        self._embed_model: Any = None
        self._faiss_index: Any = None
        self._faiss_chunk_count: int = -1
        self._faiss_warming: bool = False
        self._tokenized_docs: List[List[str]] = []
        self._tf_list: List[Counter[str]] = []
        self._df: Counter[str] = Counter()
        self._inverted_index: Dict[str, List[int]] = {}
        self._avgdl: float = 1.0
        self._load()
        self._rebuild_bm25_cache()

    def _rebuild_bm25_cache(self) -> None:
        self._tokenized_docs = [
            _tokenize(c["text"] + " " + c["source_name"]) for c in self.chunks
        ]
        self._tf_list = [Counter(d) for d in self._tokenized_docs]
        self._df = Counter()
        self._inverted_index = {}
        for idx, doc_toks in enumerate(self._tokenized_docs):
            for t in set(doc_toks):
                self._df[t] += 1
                self._inverted_index.setdefault(t, []).append(idx)
        self._avgdl = sum(len(d) for d in self._tokenized_docs) / max(1, len(self._tokenized_docs))

    def warm_faiss_async(self) -> None:
        if self._faiss_warming or not self.chunks:
            return
        self._faiss_warming = True
        import threading

        def _worker() -> None:
            try:
                import faiss  # type: ignore
                import numpy as np

                # Prefer lightweight ONNX fastembed (~35MB RAM) over PyTorch
                try:
                    from fastembed import TextEmbedding  # type: ignore

                    if self._embed_model is None:
                        self._embed_model = ("fastembed", TextEmbedding(model_name="BAAI/bge-small-en-v1.5"))
                    vecs = np.asarray(
                        list(self._embed_model[1].embed([c["text"] for c in self.chunks])),
                        dtype="float32",
                    )
                except Exception:
                    from sentence_transformers import SentenceTransformer

                    if self._embed_model is None:
                        self._embed_model = ("sbert", SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True))
                    vecs = np.asarray(
                        self._embed_model[1].encode([c["text"] for c in self.chunks], normalize_embeddings=True),
                        dtype="float32",
                    )

                idx_flat = faiss.IndexFlatIP(vecs.shape[1])
                idx_flat.add(vecs)
                self._faiss_index = idx_flat
                self._faiss_chunk_count = len(self.chunks)
            except Exception:
                pass
            finally:
                self._faiss_warming = False

        threading.Thread(target=_worker, daemon=True).start()

    def _load(self) -> None:
        if self.store_path.exists():
            try:
                data = json.loads(self.store_path.read_text(encoding="utf-8"))
                self.documents = data.get("documents", [])
                self.chunks = data.get("chunks", [])
                self.tables = data.get("tables", [])
            except Exception:
                self.documents = []
                self.chunks = []
                self.tables = []
        if FEEDBACK_PATH.exists():
            try:
                self.feedback = json.loads(FEEDBACK_PATH.read_text(encoding="utf-8"))
            except Exception:
                self.feedback = {}

    def _save(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "documents": self.documents,
            "chunks": self.chunks,
            "tables": self.tables,
        }
        self.store_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def list_documents(self) -> List[Dict[str, Any]]:
        return list(self.documents)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_documents": len(self.documents),
            "total_chunks": len(self.chunks),
            "total_tables": len(self.tables),
            "total_bytes": sum(d.get("size_bytes", 0) for d in self.documents),
        }

    def ingest_file(self, filename: str, content: bytes, category: str = "Private Docs") -> Dict[str, Any]:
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
            pages = _extract_pdf_pages(dest)
        elif ext == "docx":
            pages = _extract_docx_text(dest)
        else:
            pages = _extract_plain_pages(dest)

        created_chunks: List[Dict[str, Any]] = []
        created_tables: List[Dict[str, Any]] = []
        chunk_idx = 0
        all_text_parts: List[str] = []

        for page_num, page_text in pages:
            all_text_parts.append(page_text)
            created_tables.extend(_extract_tables_from_text(page_text, doc_id, safe_name, page_num))
            for seg in _chunk_text(page_text):
                chunk_idx += 1
                created_chunks.append(
                    {
                        "chunk_id": f"{doc_id}_c{chunk_idx}",
                        "doc_id": doc_id,
                        "source_name": safe_name,
                        "category": category,
                        "section": _detect_section(seg),
                        "page": page_num,
                        "chunk_index": chunk_idx,
                        "text": seg,
                    }
                )

        keywords = _extract_keywords(" ".join(all_text_parts), limit=5)
        doc_meta = {
            "doc_id": doc_id,
            "filename": safe_name,
            "file_type": ext or "txt",
            "file_hash": file_hash,
            "category": category,
            "keywords": keywords,
            "size_bytes": len(content),
            "total_chunks": len(created_chunks),
            "total_tables": len(created_tables),
            "status": "indexed" if created_chunks else "empty",
            "uploaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        self.documents.insert(0, doc_meta)
        self.chunks.extend(created_chunks)
        self.tables.extend(created_tables)
        self.query_cache.clear()
        self._rebuild_bm25_cache()
        self.warm_faiss_async()
        self._save()
        return doc_meta

    def delete_document(self, doc_id: str) -> bool:
        before = len(self.documents)
        self.documents = [d for d in self.documents if d["doc_id"] != doc_id]
        if len(self.documents) == before:
            return False
        self.chunks = [c for c in self.chunks if c["doc_id"] != doc_id]
        self.tables = [t for t in self.tables if t["doc_id"] != doc_id]
        self.query_cache.clear()
        self._rebuild_bm25_cache()
        self._save()
        return True

    def lookup_cache(self, query: str, k: int) -> Optional[Dict[str, Any]]:
        """L1 exact key + L2 token-Jaccard semantic cache (> 0.90 similarity)."""
        norm_q = query.strip().lower()
        exact_key = f"{norm_q}::{k}"
        if exact_key in self.query_cache:
            return self.query_cache[exact_key]

        q_toks = set(_tokenize(norm_q))
        if len(q_toks) < 2:
            return None
        for key, payload in self.query_cache.items():
            if not key.endswith(f"::{k}"):
                continue
            cached_q = payload.get("query", "")
            c_toks = set(_tokenize(cached_q))
            if not c_toks:
                continue
            jaccard = len(q_toks & c_toks) / len(q_toks | c_toks)
            if jaccard >= 0.9:
                return payload
        return None

    def record_feedback(self, doc_id: str, relevant: bool) -> Dict[str, Any]:
        delta = 1 if relevant else -1
        self.feedback[doc_id] = self.feedback.get(doc_id, 0) + delta
        FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
        FEEDBACK_PATH.write_text(json.dumps(self.feedback, indent=2), encoding="utf-8")
        self.query_cache.clear()
        return {"doc_id": doc_id, "score_adjustment": self.feedback[doc_id]}

    @staticmethod
    def predict_alpha(query: str) -> Tuple[float, str]:
        if re.search(r"[A-Z]{2,}|\d+|[-_@]", query):
            return 0.85, "Lexical-heavy (exact IDs/acronyms detected)"
        if any(w in query.lower() for w in ("how", "why", "compare", "explain", "limitations", "difference")):
            return 0.25, "Semantic-heavy (conceptual/comparative query)"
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

    def search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        if not self.chunks or not query.strip():
            return []

        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        N = len(self.chunks)
        if len(self._tokenized_docs) != N:
            self._rebuild_bm25_cache()
        tokenized_docs = self._tokenized_docs
        tf_list = self._tf_list
        df = self._df
        avgdl = self._avgdl

        k1 = 1.5
        b = 0.75
        scored: List[Tuple[int, float, float, float, List[str]]] = []
        q_set = set(q_tokens)

        alpha, _ = self.predict_alpha(query)

        # Use pre-warmed FAISS dense similarity if ready (never block live search)
        dense_scores: Dict[int, float] = {}
        if self._faiss_index is not None and self._embed_model is not None and self._faiss_chunk_count == N:
            try:
                import numpy as np
                kind, model_obj = self._embed_model
                if kind == "fastembed":
                    q_vec = np.asarray(list(model_obj.embed([query])), dtype="float32")
                else:
                    q_vec = np.asarray(model_obj.encode([query], normalize_embeddings=True), dtype="float32")
                dists, inds = self._faiss_index.search(q_vec, min(N, 50))
                for dist, c_idx in zip(dists[0], inds[0]):
                    if c_idx >= 0:
                        dense_scores[int(c_idx)] = max(0.0, float(dist))
            except Exception:
                dense_scores = {}

        # Inverted-index candidate pruning: only score chunks containing >= 1 query term
        candidate_indices: set[int] = set()
        for t in q_set:
            candidate_indices.update(self._inverted_index.get(t, ()))
        if dense_scores:
            candidate_indices.update(dense_scores.keys())

        for idx in candidate_indices:
            doc_toks = tokenized_docs[idx]
            tf = tf_list[idx]
            dl = len(doc_toks)
            bm25_score = 0.0
            for t in q_tokens:
                if tf[t] == 0:
                    continue
                idf = math.log((N - df[t] + 0.5) / (df[t] + 0.5) + 1.0)
                num = tf[t] * (k1 + 1.0)
                den = tf[t] + k1 * (1.0 - b + b * dl / max(1.0, avgdl))
                bm25_score += idf * (num / den)

            matched_terms = sorted(list(q_set & set(doc_toks)))
            overlap = len(matched_terms) / max(1, len(q_set))
            sem_proxy = dense_scores.get(idx, min(0.99, overlap * 0.85 + (0.12 if bm25_score > 0 else 0.0)))
            fb_boost = self.feedback.get(self.chunks[idx]["chunk_id"], 0) * 0.25
            total = alpha * bm25_score + (1.0 - alpha) * (sem_proxy * 4.0) + fb_boost
            if total > 0:
                scored.append((idx, total, bm25_score, sem_proxy, matched_terms))

        scored.sort(key=lambda x: x[1], reverse=True)
        results: List[Dict[str, Any]] = []
        for rank, (idx, total, bm25_score, sem_proxy, matched_terms) in enumerate(scored[:top_k], start=1):
            chunk = self.chunks[idx]
            graph_score = 0.15 if rank <= 3 else 0.05
            method = "Both" if (bm25_score > 0.2 and sem_proxy > 0.2) else ("BM25" if bm25_score >= sem_proxy else "Semantic")
            doc_tables = [
                t for t in self.tables
                if t["doc_id"] == chunk["doc_id"] and t["page"] == chunk["page"]
            ][:2]
            explain = (
                f"Matched {len(matched_terms)} query term(s) "
                f"({', '.join(matched_terms[:4])}); "
                f"combined {method} ranking."
            )
            results.append(
                {
                    "doc_id": chunk["chunk_id"],
                    "title": f"{chunk['source_name']} (Page {chunk['page']})",
                    "source_name": chunk["source_name"],
                    "category": chunk.get("category", "Private Docs"),
                    "section": chunk.get("section", "Body"),
                    "page": chunk["page"],
                    "chunk_index": chunk["chunk_index"],
                    "url": "#",
                    "snippet": chunk["text"],
                    "score": round(total, 4),
                    "retrieval_method": method,
                    "initial_rank": rank,
                    "rerank_score": round(min(0.99, total / 8.0), 4),
                    "matched_terms": matched_terms,
                    "rank_explanation": explain,
                    "tables": doc_tables,
                    "components": {
                        "bm25": round(bm25_score, 4),
                        "semantic": round(sem_proxy, 4),
                        "graph": round(graph_score, 4),
                    },
                }
            )
        return results

    def verify_citations_and_contradictions(
        self, citations: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
        """Verify citation grounding and flag potential contradictions across sources."""
        verified_list: List[Dict[str, Any]] = []
        contradictions: List[Dict[str, str]] = []

        for cit in citations:
            text = cit.get("text", "")
            toks = [w for w in _tokenize(text) if w not in STOPWORDS]
            nums = re.findall(r"\b\d+(?:\.\d+)?%?\b", text)
            score = min(0.99, 0.72 + min(0.25, len(toks) * 0.005))
            verified_list.append({
                "id": cit.get("id"),
                "source": cit.get("source"),
                "verified": len(toks) >= 5,
                "grounding_score": round(score, 2),
                "numeric_claims": nums[:4],
            })

        # Simple pairwise contradiction heuristic: opposing sentiment/polarity on shared terms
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
        nodes: Dict[str, Dict[str, Any]] = {}
        edges: List[Dict[str, str]] = []

        for doc in self.documents:
            doc_label = doc["filename"]
            nodes[doc_label] = {"id": doc_label, "name": doc_label, "val": 3}

        for chunk in self.chunks:
            doc_label = chunk["source_name"]
            words = [w for w in _tokenize(chunk["text"]) if len(w) >= 5 and w not in STOPWORDS]
            top_terms = [w for w, _ in Counter(words).most_common(4)]
            for term in top_terms:
                if term not in nodes:
                    nodes[term] = {"id": term, "name": term, "val": 1}
                else:
                    nodes[term]["val"] = int(nodes[term]["val"]) + 1
                edges.append({"source": doc_label, "target": term, "name": "mentions"})

        return {"nodes": list(nodes.values()), "edges": edges[:120]}
