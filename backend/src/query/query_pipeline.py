"""
Unified Query Understanding, Multimodal Syntax Parser, Boolean AST Compiler,
PRF/Entity Query Expansion, and Verified Zero-Result Recovery Planner.

Combines patterns from:
- Synorive: MultimodalQueryParser (separated keyword_text vs semantic_text, word-boundary -exclude) & RecoveryPlanner
- research_paper_search_engine: BooleanQueryCompiler (Lexer -> Recursive-Descent Parser -> AST -> Evaluator)
- seekr: Conversational prefix stripping, gibberish rejection, technical token preservation (C++, crispr-cas9)
- verix-search: Intent classification & domain entity expansion
- SearchEngineIR: RM3-style Pseudo-Relevance Feedback (PRF) term expansion
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# 1. Multimodal Query Syntax Parser (Synorive)
# ---------------------------------------------------------------------------

_DIRECTIVE_RE = re.compile(
    r"(?:^|\s)(type|ext|category|cat|section|sec|page|source):(\"[^\"]+\"|\S+)",
    re.IGNORECASE,
)
_NEGATIVE_RE = re.compile(r"(?:^|\s)-([a-zA-Z][a-zA-Z0-9_]{1,32})\b")
_QUOTED_RE = re.compile(r'"([^"]+)"')


@dataclass
class ParsedQuery:
    raw: str
    positive_terms: List[str] = field(default_factory=list)
    negative_terms: Set[str] = field(default_factory=set)
    quoted_phrases: List[str] = field(default_factory=list)
    directives: Dict[str, str] = field(default_factory=dict)
    has_boolean_ops: bool = False

    def keyword_text(self) -> str:
        """Projection for sparse BM25/FTS5 retrieval (keeps positive terms & phrases)."""
        parts = list(self.positive_terms)
        for p in self.quoted_phrases:
            parts.append(p)
        return " ".join(parts).strip()

    def semantic_text(self) -> str:
        """
        Projection for dense vector retrieval (Synorive):
        Strips -exclude terms, boolean operators, and directives so excluded
        terms never act as positive semantic attractors.
        """
        text = self.raw
        text = _DIRECTIVE_RE.sub(" ", text)
        text = _NEGATIVE_RE.sub(" ", text)
        text = re.sub(r"\bNOT\s+[a-zA-Z0-9_-]+", " ", text)
        text = re.sub(r"\b(?:AND|OR|NOT)\b", " ", text)
        text = text.replace('"', " ").replace("(", " ").replace(")", " ")
        return re.sub(r"\s+", " ", text).strip()


def parse_multimodal_query(raw_query: str) -> ParsedQuery:
    """Parse structured directives, -exclude terms, quoted phrases, and boolean ops."""
    pq = ParsedQuery(raw=raw_query)

    # Extract directives (type:pdf, section:methods, category:ai, etc.)
    for m in _DIRECTIVE_RE.finditer(raw_query):
        key = m.group(1).lower()
        val = m.group(2).strip('"').strip()
        if key in ("ext", "type"):
            pq.directives["file_type"] = val.lstrip(".").lower()
        elif key in ("cat", "category"):
            pq.directives["category"] = val
        elif key in ("sec", "section"):
            pq.directives["section"] = val.lower()
        elif key == "page":
            pq.directives["page"] = val
        elif key == "source":
            pq.directives["source"] = val.lower()

    cleaned = _DIRECTIVE_RE.sub(" ", raw_query)

    # Extract -exclude (word-boundary guarded so UTF-8 doesn't trigger -8)
    for m in _NEGATIVE_RE.finditer(cleaned):
        pq.negative_terms.add(m.group(1).lower())
    cleaned = _NEGATIVE_RE.sub(" ", cleaned)

    # Extract NOT <term>
    for m in re.finditer(r"\bNOT\s+([a-zA-Z0-9_-]+)", cleaned):
        pq.negative_terms.add(m.group(1).lower())

    # Extract quoted phrases
    for m in _QUOTED_RE.finditer(cleaned):
        phrase = m.group(1).strip().lower()
        if phrase:
            pq.quoted_phrases.append(phrase)

    pq.has_boolean_ops = bool(re.search(r"\b(?:AND|OR|NOT)\b", cleaned))

    # Positive terms (preserve technical tokens like C++, .NET, crispr-cas9)
    no_quotes = _QUOTED_RE.sub(" ", cleaned)
    no_ops = re.sub(r"\b(?:AND|OR|NOT)\b", " ", no_quotes)
    for tok in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_.+#-]*", no_ops):
        t_low = tok.lower()
        if t_low not in pq.negative_terms:
            pq.positive_terms.append(tok)

    return pq


# ---------------------------------------------------------------------------
# 2. Boolean Query Compiler (research_paper_search_engine)
# ---------------------------------------------------------------------------

@dataclass
class TermNode:
    term: str


@dataclass
class PhraseNode:
    phrase: str


@dataclass
class NotNode:
    child: Any


@dataclass
class BinaryNode:
    op: str  # "AND" or "OR"
    left: Any
    right: Any


class BooleanQueryCompiler:
    """
    Lexer -> Recursive-Descent Parser -> AST -> Posting-List Evaluator.
    Supports AND, OR, NOT, parentheses, and "quoted phrases".
    """

    _TOK_RE = re.compile(r'"[^"]+"|\(|\)|\bAND\b|\bOR\b|\bNOT\b|[^\s()]+')

    @classmethod
    def tokenize_expr(cls, query: str) -> List[str]:
        return cls._TOK_RE.findall(query)

    @classmethod
    def parse(cls, query: str) -> Any:
        tokens = cls.tokenize_expr(query)
        if not tokens:
            raise SyntaxError("Empty query")
        pos = [0]

        def peek() -> Optional[str]:
            return tokens[pos[0]] if pos[0] < len(tokens) else None

        def consume() -> str:
            tok = tokens[pos[0]]
            pos[0] += 1
            return tok

        def parse_or() -> Any:
            node = parse_and()
            while peek() == "OR":
                consume()
                right = parse_and()
                node = BinaryNode("OR", node, right)
            return node

        def parse_and() -> Any:
            node = parse_not()
            while peek() is not None and peek() not in ("OR", ")"):
                if peek() == "AND":
                    consume()
                right = parse_not()
                node = BinaryNode("AND", node, right)
            return node

        def parse_not() -> Any:
            if peek() == "NOT":
                consume()
                return NotNode(parse_not())
            return parse_atom()

        def parse_atom() -> Any:
            tok = peek()
            if tok is None:
                raise SyntaxError("Unexpected end of query")
            if tok == "(":
                consume()
                node = parse_or()
                if peek() != ")":
                    raise SyntaxError("Unclosed parenthesis")
                consume()
                return node
            if tok in ("AND", "OR", ")"):
                raise SyntaxError(f"Unexpected operator: {tok}")
            consume()
            if tok.startswith('"') and tok.endswith('"') and len(tok) >= 2:
                return PhraseNode(tok[1:-1].strip().lower())
            return TermNode(tok.lower())

        ast = parse_or()
        if pos[0] < len(tokens):
            raise SyntaxError(f"Unexpected trailing token: {tokens[pos[0]]}")
        return ast

    @classmethod
    def evaluate(
        cls,
        ast: Any,
        inverted_index: Dict[str, List[int]],
        all_indices: Set[int],
        chunk_texts_lower: List[str],
    ) -> Set[int]:
        if isinstance(ast, TermNode):
            sub_toks = re.findall(r"[a-z0-9]+", ast.term)
            if not sub_toks:
                return set()
            res: Optional[Set[int]] = None
            for st in sub_toks:
                hits = set(inverted_index.get(st, ()))
                res = hits if res is None else (res & hits)
            return res or set()
        if isinstance(ast, PhraseNode):
            phrase = ast.phrase
            words = re.findall(r"[a-z0-9]+", phrase)
            if not words:
                return set()
            cand = set(inverted_index.get(words[0], ()))
            for w in words[1:]:
                cand &= set(inverted_index.get(w, ()))
            return {idx for idx in cand if phrase in chunk_texts_lower[idx]}
        if isinstance(ast, NotNode):
            return all_indices - cls.evaluate(ast.child, inverted_index, all_indices, chunk_texts_lower)
        if isinstance(ast, BinaryNode):
            left = cls.evaluate(ast.left, inverted_index, all_indices, chunk_texts_lower)
            right = cls.evaluate(ast.right, inverted_index, all_indices, chunk_texts_lower)
            return (left & right) if ast.op == "AND" else (left | right)
        return set()

    @classmethod
    def extract_positive_terms(cls, ast: Any) -> List[str]:
        if isinstance(ast, TermNode):
            return re.findall(r"[a-z0-9]+", ast.term)
        if isinstance(ast, PhraseNode):
            return re.findall(r"[a-z0-9]+", ast.phrase)
        if isinstance(ast, NotNode):
            return []
        if isinstance(ast, BinaryNode):
            return cls.extract_positive_terms(ast.left) + cls.extract_positive_terms(ast.right)
        return []


# ---------------------------------------------------------------------------
# 3. Query Understanding, Gibberish Rejection & Expansion (seekr, verix, IR)
# ---------------------------------------------------------------------------

_CONV_PREFIX_RE = re.compile(
    r"^(?:can you |could you |please )?(?:tell me about|explain|what is|what are|how does|how do|show me|find me|search for)\s+",
    re.IGNORECASE,
)

_ACRONYMS: Dict[str, str] = {
    "rag": "retrieval augmented generation",
    "rrf": "reciprocal rank fusion",
    "ltr": "learning to rank",
    "crag": "corrective retrieval augmented generation",
    "llm": "large language model",
    "nlp": "natural language processing",
    "bm25": "best matching 25",
    "hnsw": "hierarchical navigable small world",
    "ner": "named entity recognition",
}

_ENTITY_EXPANSIONS: Dict[str, List[str]] = {
    "coding agent": ["SWE-agent", "OpenHands", "ReAct"],
    "hybrid search": ["BM25", "dense retrieval", "reciprocal rank fusion"],
    "reranker": ["cross-encoder", "ColBERT", "MonoT5"],
    "citation verification": ["entailment", "hallucination", "grounding"],
}


class QueryUnderstanding:
    """Query normalization, gibberish rejection, intent routing, and expansion."""

    @staticmethod
    def strip_conversational_prefix(query: str) -> str:
        stripped = _CONV_PREFIX_RE.sub("", query.strip()).strip()
        return stripped if len(stripped) >= 2 else query.strip()

    @staticmethod
    def detect_gibberish(query: str) -> bool:
        q = query.strip()
        if not q:
            return True
        # Excessive repeated characters (e.g. aaaaaaaa)
        if re.search(r"(.)\1{5,}", q):
            return True
        # Only punctuation / symbols
        alnum = re.findall(r"[a-zA-Z0-9]", q)
        if not alnum:
            return True
        # Long single consonant-only mash (> 12 chars with no vowels)
        for tok in q.split():
            if len(tok) >= 12 and tok.isalpha() and not re.search(r"[aeiouyAEIOUY]", tok):
                return True
        return False

    @staticmethod
    def classify_intent(query: str) -> str:
        q = query.lower()
        if any(w in q for w in ("compare", "vs", "versus", "difference", "trade-off", "tradeoff")):
            return "comparative"
        if any(w in q for w in ("error", "fix", "debug", "fail", "exception", "crash", "bug")):
            return "troubleshooting"
        if any(w in q for w in ("why", "how", "explain", "architecture", "design", "mechanism")):
            return "explanatory"
        return "factual"

    @staticmethod
    def expand_query_terms(query: str) -> Tuple[str, List[str]]:
        """Expand acronyms and canonical domain entities without mutating boolean queries."""
        expanded = query
        added: List[str] = []
        for abbr, full in _ACRONYMS.items():
            if re.search(rf"\b{re.escape(abbr)}\b", query, re.IGNORECASE):
                expanded = f"{expanded} {full}"
                added.append(full)
        q_low = query.lower()
        for key, entities in _ENTITY_EXPANSIONS.items():
            if key in q_low:
                for ent in entities:
                    if ent.lower() not in q_low:
                        expanded = f"{expanded} {ent}"
                        added.append(ent)
        return expanded, added

    @staticmethod
    def prf_expand_terms(
        query_tokens: List[str],
        top_doc_tokens: List[List[str]],
        stopwords: Set[str],
        fb_terms: int = 4,
    ) -> List[str]:
        """
        RM3-inspired Pseudo-Relevance Feedback (SearchEngineIR):
        Extract high-frequency informative terms from top-N initial BM25 docs.
        """
        if not top_doc_tokens:
            return []
        q_set = set(query_tokens)
        counts: Counter[str] = Counter()
        for toks in top_doc_tokens:
            for t in toks:
                if len(t) >= 4 and t not in stopwords and t not in q_set:
                    counts[t] += 1
        return [term for term, _ in counts.most_common(fb_terms)]


# ---------------------------------------------------------------------------
# 4. Verified Zero-Result / Weak-Match Recovery Planner (Synorive)
# ---------------------------------------------------------------------------

def build_recovery_suggestions(
    raw_query: str,
    parsed: ParsedQuery,
    spellcheck_fn: Callable[[str], List[str]],
    count_hits_fn: Callable[[str, bool], int],
) -> List[Dict[str, Any]]:
    """
    Generate candidate recovery actions and execute each to return verified hit counts.
    `count_hits_fn(query_text, keep_filters)` returns exact matching result count.
    """
    suggestions: List[Dict[str, Any]] = []
    seen_labels: set[str] = set()

    def _add(action: str, label: str, cand_q: str, keep_filters: bool) -> None:
        if label in seen_labels or not cand_q.strip():
            return
        hits = count_hits_fn(cand_q, keep_filters)
        if hits > 0:
            seen_labels.add(label)
            suggestions.append(
                {
                    "action": action,
                    "label": f"{label} -> {hits} result(s)",
                    "query": cand_q,
                    "keep_filters": keep_filters,
                    "verified_hits": hits,
                }
            )

    # 1. Drop structured directives / filters
    if parsed.directives:
        no_filter_q = parsed.semantic_text() or parsed.keyword_text()
        _add("drop_filters", "Remove active filters", no_filter_q, False)

    # 2. Relax quoted phrases to unquoted terms
    if parsed.quoted_phrases:
        relaxed = raw_query.replace('"', "")
        _add("relax_quotes", "Search without exact phrase quotes", relaxed, True)

    # 3. Relax boolean AND -> OR
    if parsed.has_boolean_ops:
        or_q = re.sub(r"\bAND\b", "OR", raw_query)
        _add("relax_boolean", "Relax AND to OR", or_q, True)

    # 4. Spellcheck suggestions
    for corr in spellcheck_fn(parsed.semantic_text() or raw_query):
        _add("spellcheck", f"Try spelling '{corr}'", corr, True)

    suggestions.sort(key=lambda s: s["verified_hits"], reverse=True)
    return suggestions[:4]
