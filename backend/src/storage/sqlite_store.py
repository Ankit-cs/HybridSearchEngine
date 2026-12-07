"""
Persistent SQLite WAL + FTS5 + L2 Semantic Cache + Persistent Vector Index (Flat -> HNSW-SQ8).
Combines patterns from PixelRead (WAL + FTS5 prefix BM25 + snippets), Synorive (int8 HNSW auto-takeover),
rabbithole (Randomized SVD/LSA fallback), and seekr/verix-search (L2 semantic query cache).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _build_fts_query(raw_query: str) -> str:
    """Sanitize a raw query into a safe FTS5 prefix-wildcard OR expression."""
    tokens = re.findall(r"[a-zA-Z0-9_]+", raw_query.lower())
    if not tokens:
        return ""
    # Deduplicate while preserving order; limit to 16 terms
    seen: set[str] = set()
    clean: List[str] = []
    for t in tokens:
        if t not in seen and len(t) >= 1:
            seen.add(t)
            clean.append(f'"{t}"*')
        if len(clean) >= 16:
            break
    return " OR ".join(clean)


class RandomizedLSABackend:
    """
    Zero-GPU 48D Randomized SVD/LSA dense fallback (inspired by rabbithole).
    Used when FAISS / neural embedding models are unavailable or offline.
    """

    def __init__(self, dim: int = 48, min_df: int = 1) -> None:
        self.dim = dim
        self.min_df = min_df
        self.vocab: Dict[str, int] = {}
        self.idf: Optional[np.ndarray] = None
        self.proj: Optional[np.ndarray] = None
        self.doc_vecs: Optional[np.ndarray] = None

    @staticmethod
    def _toks(text: str) -> List[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def fit(self, texts: List[str]) -> None:
        n = len(texts)
        if n == 0:
            self.doc_vecs = None
            return
        df: Dict[str, int] = {}
        tokenized = [self._toks(t) for t in texts]
        for toks in tokenized:
            for t in set(toks):
                df[t] = df.get(t, 0) + 1

        effective_min_df = 2 if n >= 20 else self.min_df
        # Cap vocab to top 4000 terms by DF so memory stays bounded at 10,000+ docs
        terms_sorted = sorted(
            [t for t, c in df.items() if c >= effective_min_df],
            key=lambda t: df[t],
            reverse=True,
        )[:4000]
        terms = sorted(terms_sorted)
        if not terms:
            terms = sorted(df.keys())
        if not terms:
            self.doc_vecs = None
            return

        self.vocab = {t: i for i, t in enumerate(terms)}
        v = len(terms)
        self.idf = np.array([math.log((n + 1.0) / (df[t] + 1.0)) + 1.0 for t in terms], dtype=np.float32)

        mat = np.zeros((n, v), dtype=np.float32)
        for row, toks in enumerate(tokenized):
            counts: Dict[int, int] = {}
            for t in toks:
                col = self.vocab.get(t)
                if col is not None:
                    counts[col] = counts.get(col, 0) + 1
            for col, cnt in counts.items():
                mat[row, col] = (1.0 + math.log(cnt)) * self.idf[col]

        k = min(self.dim, min(n, v))
        if k <= 0:
            self.doc_vecs = None
            return

        rng = np.random.default_rng(42)
        omega = rng.standard_normal((v, k), dtype=np.float32)
        y = mat @ omega
        # One power iteration for sharper range finding
        z = mat.T @ y
        q, _ = np.linalg.qr(mat @ z)
        b = q.T @ mat  # (k, v)
        u_b, _, vt = np.linalg.svd(b, full_matrices=False)
        self.proj = vt.T.astype(np.float32)  # (v, k)
        vecs = mat @ self.proj
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.doc_vecs = (vecs / norms).astype(np.float32)

    def encode_query(self, query: str) -> Optional[np.ndarray]:
        if self.proj is None or self.idf is None or not self.vocab:
            return None
        q_vec = np.zeros(len(self.vocab), dtype=np.float32)
        counts: Dict[int, int] = {}
        for t in self._toks(query):
            col = self.vocab.get(t)
            if col is not None:
                counts[col] = counts.get(col, 0) + 1
        if not counts:
            return None
        for col, cnt in counts.items():
            q_vec[col] = (1.0 + math.log(cnt)) * self.idf[col]
        emb = q_vec @ self.proj
        norm = float(np.linalg.norm(emb))
        if norm == 0.0:
            return None
        return (emb / norm).astype(np.float32)

    def search(self, query: str, top_k: int = 50) -> Dict[int, float]:
        if self.doc_vecs is None or len(self.doc_vecs) == 0:
            return {}
        q_emb = self.encode_query(query)
        if q_emb is None:
            return {}
        sims = self.doc_vecs @ q_emb
        k = min(top_k, len(sims))
        top_idx = np.argpartition(sims, -k)[-k:]
        top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
        return {int(i): max(0.0, float(sims[i])) for i in top_idx if sims[i] > 0.0}


class PersistentVectorIndex:
    """
    Persistent FAISS vector index with exact-scan (IndexFlatIP) below `hnsw_threshold`
    and automatic HNSW-SQ8 (int8 scalar quantization) takeover at scale (Synorive).
    Persists vectors & index to disk so restarts do not recompute embeddings.
    """

    def __init__(self, index_dir: Path, kb_id: str = "default", hnsw_threshold: int = 10_000) -> None:
        self.index_dir = index_dir
        self.kb_id = kb_id
        self.hnsw_threshold = hnsw_threshold
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.faiss_path = self.index_dir / f"{kb_id}_vectors.faiss"
        self.meta_path = self.index_dir / f"{kb_id}_vectors_meta.json"
        self.vecs_path = self.index_dir / f"{kb_id}_vectors.npy"
        self._lock = threading.RLock()
        self.index: Any = None
        self.chunk_ids: List[str] = []
        self.index_type: str = "none"
        self.dim: int = 0
        self._load()

    def _load(self) -> None:
        if not (self.faiss_path.exists() and self.meta_path.exists()):
            return
        try:
            import faiss  # type: ignore

            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self.chunk_ids = meta.get("chunk_ids", [])
            self.index_type = meta.get("index_type", "flat")
            self.dim = int(meta.get("dim", 0))
            self.index = faiss.read_index(str(self.faiss_path))
        except Exception:
            self.index = None
            self.chunk_ids = []
            self.index_type = "none"

    def build_and_save(self, chunk_ids: List[str], vectors: np.ndarray) -> str:
        with self._lock:
            import faiss  # type: ignore

            vecs = np.asarray(vectors, dtype=np.float32)
            if vecs.ndim != 2 or len(vecs) == 0:
                self.clear()
                return "empty"

            # L2-normalize for inner-product cosine similarity
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            vecs = vecs / norms

            n, d = vecs.shape
            self.dim = d
            self.chunk_ids = list(chunk_ids)

            if n >= self.hnsw_threshold:
                idx = faiss.IndexHNSWSQ(d, faiss.ScalarQuantizer.QT_8bit, 32)
                idx.hnsw.efConstruction = 128
                idx.hnsw.efSearch = 64
                idx.train(vecs)
                idx.add(vecs)
                self.index_type = "hnsw_sq8"
            else:
                idx = faiss.IndexFlatIP(d)
                idx.add(vecs)
                self.index_type = "flat_ip"

            self.index = idx
            faiss.write_index(idx, str(self.faiss_path))
            np.save(str(self.vecs_path), vecs)
            self.meta_path.write_text(
                json.dumps(
                    {
                        "chunk_ids": self.chunk_ids,
                        "index_type": self.index_type,
                        "dim": self.dim,
                        "count": n,
                    }
                ),
                encoding="utf-8",
            )
            return self.index_type

    def search(self, query_vec: np.ndarray, top_k: int = 50) -> Dict[str, float]:
        with self._lock:
            if self.index is None or not self.chunk_ids:
                return {}
            q = np.asarray(query_vec, dtype=np.float32).reshape(1, -1)
            norm = float(np.linalg.norm(q))
            if norm > 0:
                q = q / norm
            k = min(top_k, len(self.chunk_ids))
            dists, inds = self.index.search(q, k)
            out: Dict[str, float] = {}
            for dist, pos in zip(dists[0], inds[0]):
                if 0 <= pos < len(self.chunk_ids):
                    out[self.chunk_ids[int(pos)]] = max(0.0, float(dist))
            return out

    def clear(self) -> None:
        with self._lock:
            self.index = None
            self.chunk_ids = []
            self.index_type = "none"
            for p in (self.faiss_path, self.meta_path, self.vecs_path):
                if p.exists():
                    try:
                        p.unlink()
                    except Exception:
                        pass


class SQLiteHubBackend:
    """
    Durable SQLite (WAL + FTS5) backend for KnowledgeHubStore.
    Stores documents, chunks, tables, feedback, L2 semantic cache, and corpus version.
    """

    def __init__(self, db_path: Path, kb_id: str = "default") -> None:
        self.db_path = db_path
        self.kb_id = kb_id
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    @contextmanager
    def _tx(self):
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    yield conn
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self._tx() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    kb_id TEXT NOT NULL DEFAULT 'default',
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'Private Docs',
                    keywords_json TEXT NOT NULL DEFAULT '[]',
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    total_chunks INTEGER NOT NULL DEFAULT 0,
                    total_tables INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'indexed',
                    extraction_method TEXT NOT NULL DEFAULT 'native',
                    retracted INTEGER NOT NULL DEFAULT 0,
                    popularity_prior REAL NOT NULL DEFAULT 0.0,
                    uploaded_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    kb_id TEXT NOT NULL DEFAULT 'default',
                    source_name TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'Private Docs',
                    section TEXT NOT NULL DEFAULT 'Body',
                    page INTEGER NOT NULL DEFAULT 1,
                    chunk_index INTEGER NOT NULL DEFAULT 1,
                    extraction_method TEXT NOT NULL DEFAULT 'native',
                    chunk_hash TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    doc_id UNINDEXED,
                    kb_id UNINDEXED,
                    source_name,
                    section,
                    text,
                    tokenize='unicode61'
                );

                CREATE TABLE IF NOT EXISTS doc_tables (
                    table_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    kb_id TEXT NOT NULL DEFAULT 'default',
                    source_name TEXT NOT NULL,
                    page INTEGER NOT NULL DEFAULT 1,
                    headers_json TEXT NOT NULL DEFAULT '[]',
                    rows_json TEXT NOT NULL DEFAULT '[]',
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS feedback (
                    chunk_id TEXT PRIMARY KEY,
                    score INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS semantic_cache (
                    cache_key TEXT PRIMARY KEY,
                    kb_id TEXT NOT NULL DEFAULT 'default',
                    corpus_version INTEGER NOT NULL DEFAULT 1,
                    query_text TEXT NOT NULL,
                    embedding_json TEXT,
                    payload_json TEXT NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    ttl_seconds INTEGER NOT NULL DEFAULT 600
                );

                CREATE TABLE IF NOT EXISTS meta_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            conn.execute(
                "INSERT OR IGNORE INTO meta_state(key, value) VALUES ('corpus_version', '1')"
            )

    def get_corpus_version(self) -> int:
        with self._tx() as conn:
            row = conn.execute(
                "SELECT value FROM meta_state WHERE key = 'corpus_version'"
            ).fetchone()
            return int(row["value"]) if row else 1

    def _bump_corpus_version_conn(self, conn: sqlite3.Connection) -> int:
        row = conn.execute(
            "SELECT value FROM meta_state WHERE key = 'corpus_version'"
        ).fetchone()
        ver = (int(row["value"]) if row else 1) + 1
        conn.execute(
            "INSERT OR REPLACE INTO meta_state(key, value) VALUES ('corpus_version', ?)",
            (str(ver),),
        )
        return ver

    def bump_corpus_version(self) -> int:
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    return self._bump_corpus_version_conn(conn)
            finally:
                conn.close()

    def load_all(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
        with self._tx() as conn:
            doc_rows = conn.execute(
                "SELECT * FROM documents WHERE kb_id = ? ORDER BY rowid DESC",
                (self.kb_id,),
            ).fetchall()
            documents = []
            for r in doc_rows:
                documents.append(
                    {
                        "doc_id": r["doc_id"],
                        "kb_id": r["kb_id"],
                        "filename": r["filename"],
                        "file_type": r["file_type"],
                        "file_hash": r["file_hash"],
                        "category": r["category"],
                        "keywords": json.loads(r["keywords_json"]),
                        "size_bytes": r["size_bytes"],
                        "total_chunks": r["total_chunks"],
                        "total_tables": r["total_tables"],
                        "status": r["status"],
                        "extraction_method": r["extraction_method"],
                        "retracted": bool(r["retracted"]),
                        "popularity_prior": r["popularity_prior"],
                        "uploaded_at": r["uploaded_at"],
                    }
                )

            chunk_rows = conn.execute(
                "SELECT * FROM chunks WHERE kb_id = ? ORDER BY rowid ASC",
                (self.kb_id,),
            ).fetchall()
            chunks = [dict(r) for r in chunk_rows]

            table_rows = conn.execute(
                "SELECT * FROM doc_tables WHERE kb_id = ? ORDER BY rowid ASC",
                (self.kb_id,),
            ).fetchall()
            tables = [
                {
                    "table_id": r["table_id"],
                    "doc_id": r["doc_id"],
                    "source_name": r["source_name"],
                    "page": r["page"],
                    "headers": json.loads(r["headers_json"]),
                    "rows": json.loads(r["rows_json"]),
                }
                for r in table_rows
            ]

            fb_rows = conn.execute("SELECT chunk_id, score FROM feedback").fetchall()
            feedback = {r["chunk_id"]: int(r["score"]) for r in fb_rows}
            return documents, chunks, tables, feedback

    def save_document_bundle(
        self,
        doc_meta: Dict[str, Any],
        chunks: List[Dict[str, Any]],
        tables: List[Dict[str, Any]],
    ) -> None:
        with self._tx() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO documents(
                    doc_id, kb_id, filename, file_type, file_hash, category,
                    keywords_json, size_bytes, total_chunks, total_tables,
                    status, extraction_method, retracted, popularity_prior, uploaded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_meta["doc_id"],
                    self.kb_id,
                    doc_meta["filename"],
                    doc_meta["file_type"],
                    doc_meta["file_hash"],
                    doc_meta.get("category", "Private Docs"),
                    json.dumps(doc_meta.get("keywords", [])),
                    int(doc_meta.get("size_bytes", 0)),
                    int(doc_meta.get("total_chunks", len(chunks))),
                    int(doc_meta.get("total_tables", len(tables))),
                    doc_meta.get("status", "indexed"),
                    doc_meta.get("extraction_method", "native"),
                    1 if doc_meta.get("retracted", False) else 0,
                    float(doc_meta.get("popularity_prior", 0.0)),
                    doc_meta.get("uploaded_at", ""),
                ),
            )

            for c in chunks:
                c_hash = c.get("chunk_hash") or hashlib.md5(c["text"].encode("utf-8")).hexdigest()
                conn.execute(
                    """
                    INSERT OR REPLACE INTO chunks(
                        chunk_id, doc_id, kb_id, source_name, category,
                        section, page, chunk_index, extraction_method, chunk_hash, text
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        c["chunk_id"],
                        c["doc_id"],
                        self.kb_id,
                        c["source_name"],
                        c.get("category", "Private Docs"),
                        c.get("section", "Body"),
                        int(c.get("page", 1)),
                        int(c.get("chunk_index", 1)),
                        c.get("extraction_method", "native"),
                        c_hash,
                        c["text"],
                    ),
                )
                conn.execute(
                    "DELETE FROM chunks_fts WHERE chunk_id = ?",
                    (c["chunk_id"],),
                )
                conn.execute(
                    """
                    INSERT INTO chunks_fts(chunk_id, doc_id, kb_id, source_name, section, text)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        c["chunk_id"],
                        c["doc_id"],
                        self.kb_id,
                        c["source_name"],
                        c.get("section", "Body"),
                        c["text"],
                    ),
                )

            for t in tables:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO doc_tables(
                        table_id, doc_id, kb_id, source_name, page, headers_json, rows_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        t["table_id"],
                        t["doc_id"],
                        self.kb_id,
                        t["source_name"],
                        int(t.get("page", 1)),
                        json.dumps(t.get("headers", [])),
                        json.dumps(t.get("rows", [])),
                    ),
                )
            self._bump_corpus_version_conn(conn)

    def replace_page_chunks(
        self,
        doc_id: str,
        page_num: int,
        new_chunks: List[Dict[str, Any]],
        extraction_method: str,
    ) -> None:
        """Replace chunks for a single page (used by on-demand page re-OCR)."""
        with self._tx() as conn:
            old_ids = [
                r["chunk_id"]
                for r in conn.execute(
                    "SELECT chunk_id FROM chunks WHERE doc_id = ? AND page = ? AND kb_id = ?",
                    (doc_id, page_num, self.kb_id),
                ).fetchall()
            ]
            for cid in old_ids:
                conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (cid,))
            conn.execute(
                "DELETE FROM chunks WHERE doc_id = ? AND page = ? AND kb_id = ?",
                (doc_id, page_num, self.kb_id),
            )
            for c in new_chunks:
                c_hash = c.get("chunk_hash") or hashlib.md5(c["text"].encode("utf-8")).hexdigest()
                conn.execute(
                    """
                    INSERT OR REPLACE INTO chunks(
                        chunk_id, doc_id, kb_id, source_name, category,
                        section, page, chunk_index, extraction_method, chunk_hash, text
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        c["chunk_id"],
                        c["doc_id"],
                        self.kb_id,
                        c["source_name"],
                        c.get("category", "Private Docs"),
                        c.get("section", "Body"),
                        int(c.get("page", page_num)),
                        int(c.get("chunk_index", 1)),
                        extraction_method,
                        c_hash,
                        c["text"],
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO chunks_fts(chunk_id, doc_id, kb_id, source_name, section, text)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        c["chunk_id"],
                        c["doc_id"],
                        self.kb_id,
                        c["source_name"],
                        c.get("section", "Body"),
                        c["text"],
                    ),
                )
            self._bump_corpus_version_conn(conn)

    def delete_document(self, doc_id: str) -> bool:
        with self._tx() as conn:
            cids = [
                r["chunk_id"]
                for r in conn.execute(
                    "SELECT chunk_id FROM chunks WHERE doc_id = ? AND kb_id = ?",
                    (doc_id, self.kb_id),
                ).fetchall()
            ]
            for cid in cids:
                conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (cid,))
            cur = conn.execute(
                "DELETE FROM documents WHERE doc_id = ? AND kb_id = ?",
                (doc_id, self.kb_id),
            )
            if cur.rowcount > 0:
                self._bump_corpus_version_conn(conn)
                return True
            return False

    def search_fts5(self, query: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Execute FTS5 prefix-wildcard BM25 search with highlighted snippets."""
        fts_expr = _build_fts_query(query)
        if not fts_expr:
            return []
        with self._tx() as conn:
            try:
                rows = conn.execute(
                    """
                    SELECT
                        chunk_id,
                        doc_id,
                        bm25(chunks_fts, 0.0, 0.0, 0.0, 2.0, 1.5, 1.0) AS fts_rank,
                        snippet(chunks_fts, 5, '<mark>', '</mark>', '...', 28) AS highlighted_snippet
                    FROM chunks_fts
                    WHERE chunks_fts MATCH ? AND kb_id = ?
                    ORDER BY fts_rank ASC
                    LIMIT ?
                    """,
                    (fts_expr, self.kb_id, limit),
                ).fetchall()
            except sqlite3.OperationalError:
                return []
        out: List[Dict[str, Any]] = []
        for r in rows:
            # FTS5 bm25() returns negative scores (more negative = better match)
            out.append(
                {
                    "chunk_id": r["chunk_id"],
                    "doc_id": r["doc_id"],
                    "bm25_score": max(0.0, -float(r["fts_rank"])),
                    "highlighted_snippet": r["highlighted_snippet"],
                }
            )
        return out

    def set_feedback(self, chunk_id: str, score: int) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO feedback(chunk_id, score) VALUES (?, ?)",
                (chunk_id, score),
            )

    def get_cached_query(
        self,
        cache_key: str,
        query_embedding: Optional[List[float]] = None,
        sim_threshold: float = 0.92,
    ) -> Optional[Tuple[Dict[str, Any], str]]:
        """
        Check L1 exact cache_key first, then L2 semantic cosine similarity in SQLite.
        Returns (payload, tier) where tier is 'L1-exact' or 'L2-semantic'.
        """
        now = time.time()
        ver = self.get_corpus_version()
        with self._tx() as conn:
            row = conn.execute(
                """
                SELECT payload_json, created_at, ttl_seconds
                FROM semantic_cache
                WHERE cache_key = ? AND kb_id = ? AND corpus_version = ?
                """,
                (cache_key, self.kb_id, ver),
            ).fetchone()
            if row and (now - float(row["created_at"])) <= float(row["ttl_seconds"]):
                conn.execute(
                    "UPDATE semantic_cache SET hit_count = hit_count + 1 WHERE cache_key = ?",
                    (cache_key,),
                )
                return json.loads(row["payload_json"]), "L1-exact"

            if query_embedding is not None and len(query_embedding) > 0:
                q_vec = np.asarray(query_embedding, dtype=np.float32)
                q_norm = float(np.linalg.norm(q_vec))
                if q_norm > 0:
                    q_vec = q_vec / q_norm
                    cand_rows = conn.execute(
                        """
                        SELECT cache_key, embedding_json, payload_json, created_at, ttl_seconds
                        FROM semantic_cache
                        WHERE kb_id = ? AND corpus_version = ? AND embedding_json IS NOT NULL
                        ORDER BY created_at DESC LIMIT 100
                        """,
                        (self.kb_id, ver),
                    ).fetchall()
                    best_sim = 0.0
                    best_payload = None
                    best_key = None
                    for cr in cand_rows:
                        if (now - float(cr["created_at"])) > float(cr["ttl_seconds"]):
                            continue
                        try:
                            c_vec = np.asarray(json.loads(cr["embedding_json"]), dtype=np.float32)
                            c_norm = float(np.linalg.norm(c_vec))
                            if c_norm == 0:
                                continue
                            sim = float(np.dot(q_vec, c_vec / c_norm))
                            if sim >= sim_threshold and sim > best_sim:
                                best_sim = sim
                                best_payload = json.loads(cr["payload_json"])
                                best_key = cr["cache_key"]
                        except Exception:
                            continue
                    if best_payload is not None and best_key is not None:
                        conn.execute(
                            "UPDATE semantic_cache SET hit_count = hit_count + 1 WHERE cache_key = ?",
                            (best_key,),
                        )
                        return best_payload, "L2-semantic"
        return None

    def put_cached_query(
        self,
        cache_key: str,
        query_text: str,
        payload: Dict[str, Any],
        query_embedding: Optional[List[float]] = None,
        ttl_seconds: int = 600,
    ) -> None:
        if payload.get("degraded"):
            return  # Never cache degraded responses (seekr)
        ver = self.get_corpus_version()
        with self._tx() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO semantic_cache(
                    cache_key, kb_id, corpus_version, query_text,
                    embedding_json, payload_json, hit_count, created_at, ttl_seconds
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    cache_key,
                    self.kb_id,
                    ver,
                    query_text,
                    json.dumps(query_embedding) if query_embedding is not None else None,
                    json.dumps(payload),
                    time.time(),
                    ttl_seconds,
                ),
            )
