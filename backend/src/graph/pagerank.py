"""
O(E) PageRank Authority Scoring & Weighted Concept/Citation Graph
(inspired by rabbithole, research_paper_search_engine, and RAG_Sci_EngineeringDoc).
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple


def compute_pagerank(
    nodes: List[str],
    edges: List[Tuple[str, str]],
    damping: float = 0.85,
    max_iter: int = 40,
    tol: float = 1e-6,
    personalization: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """
    O(E) per-iteration PageRank using incoming reverse-adjacency lists
    with proper dangling-node mass redistribution (rabbithole + research_paper_search_engine).
    """
    n = len(nodes)
    if n == 0:
        return {}

    node_set = set(nodes)
    out_degree: Dict[str, int] = {u: 0 for u in nodes}
    in_neighbors: Dict[str, List[str]] = {u: [] for u in nodes}

    for u, v in edges:
        if u in node_set and v in node_set and u != v:
            out_degree[u] += 1
            in_neighbors[v].append(u)

    if personalization:
        total_p = sum(max(0.0, personalization.get(u, 0.0)) for u in nodes)
        if total_p > 0:
            teleport = {u: max(0.0, personalization.get(u, 0.0)) / total_p for u in nodes}
        else:
            teleport = {u: 1.0 / n for u in nodes}
    else:
        teleport = {u: 1.0 / n for u in nodes}

    pr = dict(teleport)
    dangling_nodes = [u for u in nodes if out_degree[u] == 0]

    for _ in range(max_iter):
        dangling_mass = sum(pr[u] for u in dangling_nodes)
        next_pr: Dict[str, float] = {}
        diff = 0.0
        for v in nodes:
            rank_sum = sum(pr[u] / out_degree[u] for u in in_neighbors[v])
            val = (1.0 - damping) * teleport[v] + damping * (rank_sum + dangling_mass * teleport[v])
            next_pr[v] = val
            diff += abs(val - pr[v])
        pr = next_pr
        if diff < tol:
            break

    return pr


def build_pagerank_concept_graph(
    documents: List[Dict[str, Any]],
    chunks: List[Dict[str, Any]],
    tokenize_fn: Any,
    stopwords: Set[str],
) -> Dict[str, Any]:
    """
    Build a weighted bipartite + co-occurrence graph between documents and top
    keyphrases, and compute PageRank authority scores for every node.
    """
    node_meta: Dict[str, Dict[str, Any]] = {}
    edge_counts: Counter[Tuple[str, str]] = Counter()
    directed_edges: List[Tuple[str, str]] = []

    for doc in documents:
        label = doc["filename"]
        node_meta[label] = {"id": label, "name": label, "kind": "document", "val": 3}

    for chunk in chunks:
        doc_label = chunk["source_name"]
        if doc_label not in node_meta:
            node_meta[doc_label] = {"id": doc_label, "name": doc_label, "kind": "document", "val": 3}
        words = [w for w in tokenize_fn(chunk["text"]) if len(w) >= 5 and w not in stopwords]
        top_terms = [w for w, _ in Counter(words).most_common(4)]
        for term in top_terms:
            if term not in node_meta:
                node_meta[term] = {"id": term, "name": term, "kind": "concept", "val": 1}
            else:
                node_meta[term]["val"] = int(node_meta[term]["val"]) + 1
            edge_counts[(doc_label, term)] += 1

    # Add bidirectional edges for PageRank authority propagation
    for (src, dst), _ in edge_counts.most_common(150):
        directed_edges.append((src, dst))
        directed_edges.append((dst, src))

    pr_scores = compute_pagerank(list(node_meta.keys()), directed_edges)
    max_pr = max(pr_scores.values(), default=1.0) or 1.0

    nodes_out = []
    for nid, meta in node_meta.items():
        pr_norm = round(pr_scores.get(nid, 0.0) / max_pr, 4)
        nodes_out.append({**meta, "pagerank": pr_norm})

    edges_out = [
        {"source": src, "target": dst, "name": "mentions", "weight": cnt}
        for (src, dst), cnt in edge_counts.most_common(150)
    ]
    return {"nodes": nodes_out, "edges": edges_out}
