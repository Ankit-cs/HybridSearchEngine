"""
Advanced Hybrid Fusion, Budget-Bounded Reranking, Deduplication, and Diversification.

Combines patterns from:
- research-paper-search & SearchEngineIR: True Weighted RRF (1/(k + rank)) with rank provenance
- rushdb-engineering-research: Distribution-Based Score Fusion (DBSF)
- RAG_Sci_EngineeringDoc: Synergy-boosted dense+sparse fusion (+0.1 * min(d, s))
- verix-search: BM25 discrepancy penalties, proper-case topic-alignment reranker, two-pass dedup
- Synorive: 4-way RRF (including reranker rank), 700ms budget-bounded batch reranker, short-fragment penalty
- rabbithole: Maximal Marginal Relevance (MMR) diversification
"""
from __future__ import annotations

import hashlib
import math
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def weighted_rrf(
    ranked_lists: Dict[str, List[int]],
    weights: Optional[Dict[str, float]] = None,
    k: int = 60,
) -> Dict[int, Dict[str, Any]]:
    """
    True Weighted Reciprocal Rank Fusion over multiple ranked index lists.
    Returns {idx: {"rrf_score": float, "ranks": {modality: rank}}}.
    """
    w = weights or {name: 1.0 for name in ranked_lists}
    fused: Dict[int, Dict[str, Any]] = {}

    for modality, indices in ranked_lists.items():
        mod_w = float(w.get(modality, 1.0))
        if mod_w <= 0.0:
            continue
        for rank, idx in enumerate(indices, start=1):
            entry = fused.setdefault(idx, {"rrf_score": 0.0, "ranks": {}})
            entry["rrf_score"] += mod_w / (k + rank)
            entry["ranks"][modality] = rank
    return fused


def dbsf_normalize(scores: Sequence[float]) -> List[float]:
    """
    Distribution-Based Score Fusion (mean ± 3*std clamped to [0, 1]) (rushdb).
    Falls back to min-max when std == 0.
    """
    if not scores:
        return []
    arr = np.asarray(scores, dtype=np.float32)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if std < 1e-8:
        mn, mx = float(np.min(arr)), float(np.max(arr))
        if mx - mn < 1e-8:
            return [1.0 if mx > 0 else 0.0 for _ in scores]
        return [float((x - mn) / (mx - mn)) for x in arr]
    lo = mean - 3.0 * std
    hi = mean + 3.0 * std
    span = max(1e-8, hi - lo)
    return [float(min(1.0, max(0.0, (x - lo) / span))) for x in arr]


def synergy_and_discrepancy_score(
    bm25_norm: float,
    sem_norm: float,
    alpha: float,
    has_dense_backend: bool = True,
) -> float:
    """
    Synergy-boosted hybrid score (RAG_Sci_EngineeringDoc) with BM25 discrepancy
    penalties (verix-search):
    - Halves BM25 contribution when BM25 is high (>0.5) but semantic is low (<0.55)
    - Applies a -0.15 penalty when bm25_norm < 0.01 (pure-embedding zero-term drift)
    - Adds +0.10 * min(bm25_norm, sem_norm) when both modalities agree
    """
    eff_bm25 = bm25_norm
    if has_dense_backend and bm25_norm > 0.50 and sem_norm < 0.55:
        eff_bm25 *= 0.5

    synergy = 0.10 * min(eff_bm25, sem_norm) if (eff_bm25 > 0.05 and sem_norm > 0.05) else 0.0
    zero_bm25_penalty = 0.15 if (bm25_norm < 0.01 and sem_norm > 0.0) else 0.0
    base = alpha * eff_bm25 + (1.0 - alpha) * sem_norm
    return max(0.0, base + synergy - zero_bm25_penalty)


# ---------------------------------------------------------------------------
# Heuristic Topic-Alignment & Proper-Case Disambiguation Reranker (verix-search)
# ---------------------------------------------------------------------------

def _extract_concepts(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_.+#-]{1,}", text)


def compute_topic_alignment(query: str, doc_text: str) -> float:
    """
    Zero-latency deterministic topic-alignment score in [0, 1]:
    - 0.50 * concept coverage
    - 0.20 * bigram overlap
    - 0.30 * (1 - proper_case_penalty)
    Catches homonym hijacking (e.g. 'ReAct' vs 'react').
    """
    q_concepts = _extract_concepts(query)
    if not q_concepts:
        return 0.5

    q_low = [c.lower() for c in q_concepts]
    doc_low_text = doc_text.lower()
    doc_concepts_low = set(_extract_concepts(doc_low_text))

    # Concept coverage
    hits = sum(1 for c in set(q_low) if c in doc_concepts_low)
    concept_cov = hits / max(1, len(set(q_low)))

    # Bigram overlap
    q_bigrams = {(q_low[i], q_low[i + 1]) for i in range(len(q_low) - 1)}
    if q_bigrams:
        doc_toks = _extract_concepts(doc_low_text)
        doc_bigrams = {(doc_toks[i], doc_toks[i + 1]) for i in range(len(doc_toks) - 1)}
        bigram_cov = len(q_bigrams & doc_bigrams) / len(q_bigrams)
    else:
        bigram_cov = concept_cov

    # Proper-case disambiguation (interior capitals like ReAct, CodeAct, GraphRAG)
    case_penalty = 0.0
    interior_cap_terms = [c for c in q_concepts if any(ch.isupper() for ch in c[1:])]
    if interior_cap_terms:
        mismatches = 0
        for term in interior_cap_terms:
            if term not in doc_text and term.lower() in doc_low_text:
                mismatches += 1
        case_penalty = min(1.0, 0.3 * mismatches)

    score = 0.50 * concept_cov + 0.20 * bigram_cov + 0.30 * (1.0 - case_penalty)
    return round(min(1.0, max(0.0, score)), 4)


class BudgetedReranker:
    """
    Budget-bounded Cross-Encoder reranker (Synorive + Scholar-RAG + verix-search).
    Runs local CrossEncoder in mini-batches with a hard wall-clock budget (700ms)
    and blends with deterministic topic-alignment scoring.
    """

    MAX_CANDIDATES = 12
    MAX_DOC_CHARS = 400
    BUDGET_MS = 700.0
    BATCH_SIZE = 4

    def __init__(self) -> None:
        self._model: Any = None
        self._load_attempted: bool = False

    def _ensure_model(self) -> Any:
        if self._load_attempted:
            return self._model
        self._load_attempted = True
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(
                "cross-encoder/ms-marco-MiniLM-L-6-v2",
                local_files_only=True,
            )
        except Exception:
            self._model = None
        return self._model

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        use_neural: bool = True,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Rerank candidates in-place and return (reranked_list, telemetry).
        """
        if not candidates:
            return [], {"mode": "none", "budget_exceeded": False, "scored_count": 0}

        t0 = time.perf_counter()
        pool = candidates[: self.MAX_CANDIDATES]
        tail = candidates[self.MAX_CANDIDATES :]

        model = self._ensure_model() if use_neural else None
        neural_scores: Dict[int, float] = {}
        budget_exceeded = False

        if model is not None:
            for start in range(0, len(pool), self.BATCH_SIZE):
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if elapsed_ms >= self.BUDGET_MS:
                    budget_exceeded = True
                    break
                batch = pool[start : start + self.BATCH_SIZE]
                pairs = [[query, c.get("snippet", "")[: self.MAX_DOC_CHARS]] for c in batch]
                try:
                    preds = model.predict(pairs)
                    for offset, val in enumerate(preds):
                        # Sigmoid map raw logit to [0, 1]
                        prob = 1.0 / (1.0 + math.exp(-float(val)))
                        neural_scores[start + offset] = prob
                except Exception:
                    break

        for i, cand in enumerate(pool):
            align = compute_topic_alignment(query, cand.get("snippet", ""))
            base_norm = float(cand.get("normalized_score", 0.5))
            if i in neural_scores:
                # Blend neural cross-encoder + topic alignment + base rank
                final_rerank = 0.55 * neural_scores[i] + 0.25 * align + 0.20 * base_norm
            else:
                final_rerank = 0.40 * base_norm + 0.60 * align
            cand["rerank_score"] = round(min(0.999, max(0.0, final_rerank)), 4)
            cand["topic_alignment"] = align

        pool.sort(key=lambda x: x.get("rerank_score", 0.0), reverse=True)
        mode = "cross_encoder+alignment" if neural_scores else "heuristic_alignment"
        return pool + tail, {
            "mode": mode,
            "budget_exceeded": budget_exceeded,
            "scored_count": len(neural_scores) if neural_scores else len(pool),
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


# ---------------------------------------------------------------------------
# Deduplication, Document Capping, Short-Fragment Penalty & MMR (verix, rabbithole, Synorive)
# ---------------------------------------------------------------------------

def short_fragment_multiplier(text: str, min_words: int = 15) -> float:
    """Penalize tiny header/TOC fragments so full passages outrank headings (Synorive)."""
    wc = len(text.split())
    if wc >= min_words:
        return 1.0
    return max(0.35, wc / float(min_words))


def deduplicate_results(
    results: List[Dict[str, Any]],
    max_chunks_per_doc: int = 2,
    cosine_threshold: float = 0.93,
) -> List[Dict[str, Any]]:
    """
    Two-pass deduplication (verix-search) + per-document chunk cap (research-paper-search):
    1. Exact normalized SHA-256 text dedup
    2. Per-parent-document chunk cap (prevents one long PDF from flooding top-K)
    3. Fast token-cosine near-duplicate removal (>= 0.93)
    """
    seen_hashes: set[str] = set()
    doc_counts: Dict[str, int] = {}
    kept: List[Dict[str, Any]] = []
    kept_token_sets: List[Dict[str, int]] = []

    for item in results:
        text = item.get("snippet", "")
        norm = re.sub(r"\s+", " ", text.lower()).strip()
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            continue

        # Parent doc cap
        parent_id = str(item.get("parent_doc_id") or item.get("source_name") or item.get("doc_id"))
        if doc_counts.get(parent_id, 0) >= max_chunks_per_doc:
            continue

        # Near-duplicate token-cosine check
        toks = re.findall(r"[a-z0-9]+", norm)
        tf: Dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        norm_val = math.sqrt(sum(v * v for v in tf.values())) or 1.0

        is_near_dup = False
        for prev_tf in kept_token_sets:
            dot = sum(cnt * prev_tf.get(t, 0) for t, cnt in tf.items())
            prev_norm = math.sqrt(sum(v * v for v in prev_tf.values())) or 1.0
            if (dot / (norm_val * prev_norm)) >= cosine_threshold:
                is_near_dup = True
                break
        if is_near_dup:
            continue

        seen_hashes.add(h)
        doc_counts[parent_id] = doc_counts.get(parent_id, 0) + 1
        kept_token_sets.append(tf)
        kept.append(item)

    return kept


def mmr_diversify(
    results: List[Dict[str, Any]],
    top_k: int,
    diversity: float = 0.25,
) -> List[Dict[str, Any]]:
    """
    Maximal Marginal Relevance diversification (rabbithole):
    utility(i) = (1 - diversity) * score[i] - diversity * max_{j in selected} sim(i, j)
    """
    if len(results) <= 1 or diversity <= 0.0:
        return results[:top_k]

    token_sets = [set(re.findall(r"[a-z0-9]+", r.get("snippet", "").lower())) for r in results]
    scores = [float(r.get("normalized_score", r.get("score", 0.0))) for r in results]
    selected_idx: List[int] = []
    remaining = list(range(len(results)))

    while remaining and len(selected_idx) < top_k:
        best_i = remaining[0]
        best_util = -1e9
        for i in remaining:
            if not selected_idx:
                util = scores[i]
            else:
                max_sim = 0.0
                ti = token_sets[i]
                for j in selected_idx:
                    tj = token_sets[j]
                    if ti and tj:
                        sim = len(ti & tj) / math.sqrt(len(ti) * len(tj))
                        if sim > max_sim:
                            max_sim = sim
                util = (1.0 - diversity) * scores[i] - diversity * max_sim
            if util > best_util:
                best_util = util
                best_i = i
        selected_idx.append(best_i)
        remaining.remove(best_i)

    return [results[i] for i in selected_idx]
