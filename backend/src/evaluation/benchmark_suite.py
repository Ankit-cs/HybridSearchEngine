"""
Rigorous IR & QA Evaluation Suite:
- Precision@K, Recall@K, MRR@K, nDCG@K, MAP@K
- judged@K hole diagnostics (SearchEngineIR)
- SQuAD-style answer normalization & has_answer (Osprey)
- Paired Bootstrap 95% Confidence Intervals (rabbithole)
"""
from __future__ import annotations

import math
import random
import re
import string
from typing import Dict, List, Sequence, Tuple


def precision_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    if k <= 0 or not ranked_ids:
        return 0.0
    top = ranked_ids[:k]
    return sum(1 for d in top if d in relevant) / float(k)


def recall_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return sum(1 for d in ranked_ids[:k] if d in relevant) / float(len(relevant))


def reciprocal_rank(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    for idx, d in enumerate(ranked_ids[:k], start=1):
        if d in relevant:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[str], qrels: Dict[str, float], k: int) -> float:
    if k <= 0 or not qrels:
        return 0.0
    dcg = 0.0
    for idx, d in enumerate(ranked_ids[:k], start=1):
        rel = float(qrels.get(d, 0.0))
        if rel > 0:
            dcg += (2.0 ** rel - 1.0) / math.log2(idx + 1)
    ideal_rels = sorted([float(r) for r in qrels.values() if r > 0], reverse=True)[:k]
    idcg = sum((2.0 ** r - 1.0) / math.log2(i + 1) for i, r in enumerate(ideal_rels, start=1))
    return (dcg / idcg) if idcg > 0 else 0.0


def judged_at_k(ranked_ids: Sequence[str], judged_pool: set[str], k: int) -> float:
    """Fraction of top-k results that have explicit relevance judgments (SearchEngineIR)."""
    if k <= 0 or not ranked_ids:
        return 0.0
    top = ranked_ids[:k]
    return sum(1 for d in top if d in judged_pool) / float(len(top))


def normalize_answer(text: str) -> str:
    """SQuAD-style normalization replacing punctuation with spaces (Osprey)."""
    lowered = text.lower()
    no_punc = "".join(" " if ch in string.punctuation else ch for ch in lowered)
    no_art = re.sub(r"\b(?:a|an|the)\b", " ", no_punc)
    return " ".join(no_art.split())


def has_answer(passage: str, gold_answers: Sequence[str]) -> bool:
    norm_p = f" {normalize_answer(passage)} "
    for ans in gold_answers:
        norm_a = normalize_answer(ans)
        if norm_a and f" {norm_a} " in norm_p:
            return True
    return False


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_resamples: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Compute 95% paired bootstrap confidence interval for mean(scores_b - scores_a) (rabbithole).
    """
    n = min(len(scores_a), len(scores_b))
    if n == 0:
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    diffs = [float(scores_b[i]) - float(scores_a[i]) for i in range(n)]
    rng = random.Random(seed)
    boot_means: List[float] = []
    for _ in range(n_resamples):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boot_means.append(sum(sample) / n)
    boot_means.sort()
    lo_idx = max(0, int(0.025 * len(boot_means)))
    hi_idx = min(len(boot_means) - 1, int(0.975 * len(boot_means)))
    return {
        "mean_diff": round(sum(diffs) / n, 4),
        "ci_low": round(boot_means[lo_idx], 4),
        "ci_high": round(boot_means[hi_idx], 4),
    }
