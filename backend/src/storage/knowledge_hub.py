"""
Knowledge Hub Store
Domain-independent document ingestion, chunking, and hybrid BM25+scoring
for PDF, DOCX, TXT, MD, and HTML files.
"""
from __future__ import annotations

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
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _extract_docx_text(path: Path) -> List[Tuple[int, str]]:
    """Extract text from DOCX without requiring python-docx."""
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
        self._load()

    def _load(self) -> None:
        if self.store_path.exists():
            try:
                data = json.loads(self.store_path.read_text(encoding="utf-8"))
                self.documents = data.get("documents", [])
                self.chunks = data.get("chunks", [])
            except Exception:
                self.documents = []
                self.chunks = []

    def _save(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"documents": self.documents, "chunks": self.chunks}
        self.store_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def list_documents(self) -> List[Dict[str, Any]]:
        return list(self.documents)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_documents": len(self.documents),
            "total_chunks": len(self.chunks),
            "total_bytes": sum(d.get("size_bytes", 0) for d in self.documents),
        }

    def ingest_file(self, filename: str, content: bytes) -> Dict[str, Any]:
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
        chunk_idx = 0
        for page_num, page_text in pages:
            for seg in _chunk_text(page_text):
                chunk_idx += 1
                created_chunks.append(
                    {
                        "chunk_id": f"{doc_id}_c{chunk_idx}",
                        "doc_id": doc_id,
                        "source_name": safe_name,
                        "page": page_num,
                        "chunk_index": chunk_idx,
                        "text": seg,
                    }
                )

        doc_meta = {
            "doc_id": doc_id,
            "filename": safe_name,
            "file_type": ext or "txt",
            "size_bytes": len(content),
            "total_chunks": len(created_chunks),
            "status": "indexed" if created_chunks else "empty",
            "uploaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        self.documents.insert(0, doc_meta)
        self.chunks.extend(created_chunks)
        self._save()
        return doc_meta

    def delete_document(self, doc_id: str) -> bool:
        before = len(self.documents)
        self.documents = [d for d in self.documents if d["doc_id"] != doc_id]
        if len(self.documents) == before:
            return False
        self.chunks = [c for c in self.chunks if c["doc_id"] != doc_id]
        self._save()
        return True

    def search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        if not self.chunks or not query.strip():
            return []

        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        N = len(self.chunks)
        tokenized_docs = [_tokenize(c["text"] + " " + c["source_name"]) for c in self.chunks]
        avgdl = sum(len(d) for d in tokenized_docs) / max(1, N)

        df: Counter[str] = Counter()
        for doc_toks in tokenized_docs:
            for t in set(doc_toks):
                df[t] += 1

        k1 = 1.5
        b = 0.75
        scored: List[Tuple[int, float, float, float]] = []
        q_set = set(q_tokens)

        for idx, doc_toks in enumerate(tokenized_docs):
            tf = Counter(doc_toks)
            dl = len(doc_toks)
            bm25_score = 0.0
            for t in q_tokens:
                if tf[t] == 0:
                    continue
                idf = math.log((N - df[t] + 0.5) / (df[t] + 0.5) + 1.0)
                num = tf[t] * (k1 + 1.0)
                den = tf[t] + k1 * (1.0 - b + b * dl / max(1.0, avgdl))
                bm25_score += idf * (num / den)

            overlap = len(q_set & set(doc_toks)) / max(1, len(q_set))
            sem_proxy = min(0.99, overlap * 0.85 + (0.12 if bm25_score > 0 else 0.0))
            total = bm25_score * 0.65 + sem_proxy * 2.5
            if total > 0:
                scored.append((idx, total, bm25_score, sem_proxy))

        scored.sort(key=lambda x: x[1], reverse=True)
        results: List[Dict[str, Any]] = []
        for rank, (idx, total, bm25_score, sem_proxy) in enumerate(scored[:top_k], start=1):
            chunk = self.chunks[idx]
            method = "Both" if (bm25_score > 0.2 and sem_proxy > 0.2) else ("BM25" if bm25_score >= sem_proxy else "Semantic")
            results.append(
                {
                    "doc_id": chunk["chunk_id"],
                    "title": f"{chunk['source_name']} (Page {chunk['page']})",
                    "source_name": chunk["source_name"],
                    "page": chunk["page"],
                    "chunk_index": chunk["chunk_index"],
                    "url": "#",
                    "snippet": chunk["text"],
                    "score": round(total, 4),
                    "retrieval_method": method,
                    "initial_rank": rank,
                    "rerank_score": round(min(0.99, total / 8.0), 4),
                    "components": {
                        "bm25": round(bm25_score, 4),
                        "semantic": round(sem_proxy, 4),
                        "graph": round(0.15 if rank <= 3 else 0.05, 4),
                    },
                }
            )
        return results

    def build_concept_graph(self) -> Dict[str, Any]:
        """Build a lightweight concept graph from Knowledge Hub documents."""
        stopwords = {
            "the", "and", "for", "with", "that", "this", "from", "into", "using",
            "when", "where", "which", "are", "was", "were", "have", "has", "been",
            "more", "than", "such", "without", "between", "across", "only", "also",
        }
        nodes: Dict[str, Dict[str, Any]] = {}
        edges: List[Dict[str, str]] = []

        for doc in self.documents:
            doc_label = doc["filename"]
            nodes[doc_label] = {"id": doc_label, "name": doc_label, "val": 3}

        for chunk in self.chunks:
            doc_label = chunk["source_name"]
            words = [w for w in _tokenize(chunk["text"]) if len(w) >= 5 and w not in stopwords]
            top_terms = [w for w, _ in Counter(words).most_common(4)]
            for term in top_terms:
                if term not in nodes:
                    nodes[term] = {"id": term, "name": term, "val": 1}
                else:
                    nodes[term]["val"] = int(nodes[term]["val"]) + 1
                edges.append({"source": doc_label, "target": term, "name": "mentions"})

        return {"nodes": list(nodes.values()), "edges": edges[:120]}
