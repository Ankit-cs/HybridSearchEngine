"""
RAG Grounding, Prompt Injection Defense, Citation Post-Processing,
Token-Budget Truncation, and Extract-Only AnswerCard.

Combines patterns from:
- seekr: PromptInjectionGuard (<source> XML isolation + suspicious pattern detection) & CitationPostProcessor
- verix-search: Token-budget-aware result truncation (compute_token_budget) & claim verification
- Synorive: Extract-only grounded AnswerCard (zero-hallucination verbatim sentences)
"""
from __future__ import annotations

import html
import re
from typing import Any, Dict, List, Tuple


_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(?:your\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(?:a|an)\s+", re.IGNORECASE),
    re.compile(r"<\s*/?\s*system\s*>", re.IGNORECASE),
]


def detect_suspicious_patterns(text: str) -> List[str]:
    hits: List[str] = []
    for pat in _INJECTION_PATTERNS:
        if pat.search(text):
            hits.append(pat.pattern)
    return hits


def format_safe_source_block(
    idx: int,
    source_name: str,
    page: int,
    text: str,
) -> Tuple[str, bool]:
    """
    Sanitize and wrap a retrieved passage in escaped <source> XML tags (seekr).
    Returns (formatted_block, had_injection_warning).
    """
    suspicious = detect_suspicious_patterns(text)
    escaped_text = html.escape(text, quote=False)
    safe_name = html.escape(source_name, quote=True)
    warn_attr = ' warning="possible-prompt-injection"' if suspicious else ""
    block = f'<source id="{idx}" name="{safe_name}" page="{page}"{warn_attr}>\n{escaped_text}\n</source>'
    return block, bool(suspicious)


def truncate_context_to_budget(
    passages: List[Dict[str, Any]],
    max_tokens: int = 3000,
    base_overhead_tokens: int = 50,
) -> List[Dict[str, Any]]:
    """
    Token-budget-aware context truncation (verix-search):
    Deterministically caps snippets so total prompt context fits `max_tokens`.
    """
    available_tokens = max(100, max_tokens - base_overhead_tokens)
    max_total_chars = available_tokens * 4  # ~4 chars per token
    if not passages:
        return []

    per_item_cap = max(180, max_total_chars // len(passages))
    trimmed: List[Dict[str, Any]] = []
    used_chars = 0
    for p in passages:
        if used_chars >= max_total_chars:
            break
        remaining = max_total_chars - used_chars
        cap = min(per_item_cap, remaining)
        snip = str(p.get("snippet", ""))
        if len(snip) > cap:
            snip = snip[: max(0, cap - 3)].rstrip() + "..."
        copy = dict(p)
        copy["snippet"] = snip
        used_chars += len(snip)
        trimmed.append(copy)
    return trimmed


def post_process_citations(
    answer: str,
    citations: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Verify [n] inline citation bounds and extract the best-matching supporting
    sentence excerpt from each cited source (seekr + verix-search).
    """
    cited_nums = [int(m) for m in re.findall(r"\[(\d+)\]", answer)]
    valid_ids = {int(c["id"]) for c in citations if "id" in c}
    invalid_refs = sorted({n for n in cited_nums if n not in valid_ids})
    used_refs = sorted({n for n in cited_nums if n in valid_ids})

    # Map answer sentences to best supporting excerpt in cited passages
    ans_tokens = set(re.findall(r"[a-z0-9]{4,}", answer.lower()))
    verified_details: List[Dict[str, Any]] = []
    for c in citations:
        cid = int(c.get("id", 0))
        text = str(c.get("text", ""))
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 15]
        best_excerpt = sents[0] if sents else text[:180]
        best_overlap = -1
        for s in sents:
            s_toks = set(re.findall(r"[a-z0-9]{4,}", s.lower()))
            ov = len(ans_tokens & s_toks)
            if ov > best_overlap:
                best_overlap = ov
                best_excerpt = s
        verified_details.append(
            {
                "id": cid,
                "source": c.get("source"),
                "page": c.get("page", 1),
                "cited_in_answer": cid in used_refs,
                "supporting_excerpt": best_excerpt[:240],
                "overlap_terms": max(0, best_overlap),
            }
        )

    grounding_ratio = (
        len(used_refs) / max(1, len(set(cited_nums)))
        if cited_nums
        else (1.0 if citations else 0.0)
    )
    return {
        "valid": len(invalid_refs) == 0,
        "used_citation_ids": used_refs,
        "invalid_citation_ids": invalid_refs,
        "grounding_ratio": round(grounding_ratio, 2),
        "details": verified_details,
    }


def build_extract_only_answer_card(
    query: str,
    passages: List[Dict[str, Any]],
    max_sentences: int = 2,
) -> Dict[str, Any]:
    """
    Extract-only grounded AnswerCard (Synorive):
    Never paraphrases or hallucinates; picks the top 1-2 highest query-coverage
    verbatim sentences with exact source & page provenance.
    """
    if not passages:
        return {"available": False, "sentences": [], "query": query}

    q_toks = set(re.findall(r"[a-z0-9]{3,}", query.lower()))
    scored_sents: List[Tuple[float, str, str, int]] = []
    for p in passages[:5]:
        src = str(p.get("source_name", p.get("title", "Document")))
        page = int(p.get("page", 1))
        text = str(p.get("snippet", ""))
        for sent in re.split(r"(?<=[.!?])\s+", text):
            sent = sent.strip()
            if len(sent) < 25:
                continue
            s_toks = set(re.findall(r"[a-z0-9]{3,}", sent.lower()))
            cov = len(q_toks & s_toks) / max(1, len(q_toks))
            score = cov + 0.2 * float(p.get("normalized_score", 0.5))
            scored_sents.append((score, sent, src, page))

    scored_sents.sort(key=lambda x: x[0], reverse=True)
    picked = []
    seen_text: set[str] = set()
    for sc, sent, src, page in scored_sents:
        if sent in seen_text:
            continue
        seen_text.add(sent)
        picked.append({"text": sent, "source": src, "page": page, "score": round(sc, 3)})
        if len(picked) >= max_sentences:
            break

    return {
        "available": bool(picked),
        "query": query,
        "sentences": picked,
        "mode": "extract-only",
    }
