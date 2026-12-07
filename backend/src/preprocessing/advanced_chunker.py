"""
Advanced Unicode Text Analyzer & Sentence-Aware Bounded Chunking.
Combines patterns from:
- Osprey: Index/query-symmetric Unicode NFKC + accent folding + possessive stripping + byte offsets + tail merging
- seekr: Sentence-boundary sliding window + title grounding before embedding
- research-paper-discovery: tiktoken exact token counting
- Scholar-RAG / RAG_Sci_EngineeringDoc: academic noise cleaning & MD5 content-addressable chunk deduplication
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


ANALYZER_VERSION = 1

_ABBREV_RE = re.compile(
    r"\b(?:Dr|Mr|Mrs|Ms|Prof|Inc|Ltd|Corp|vs|etc|e\.g|i\.e|Fig|Figs|Eq|Eqs|Sec|Ref|Refs|Vol|No|al)\.$",
    re.IGNORECASE,
)

_SECTION_SPLIT_RE = re.compile(
    r"(?im)^(?:\d+(?:\.\d+)*\.?\s+)?(abstract|introduction|related work|background|methodology|methods|architecture|experiments|results|evaluation|discussion|limitations|conclusion|references)\b[:\s]*$"
)


@dataclass
class AnalyzedToken:
    term: str
    begin: int
    end: int


class UnicodeTextAnalyzer:
    """
    Index/query-symmetric Unicode text analyzer (inspired by Osprey).
    Performs NFKC normalization, combining-mark stripping (café -> cafe),
    case folding, possessive 's stripping, and byte-offset tracking.
    """

    VERSION = ANALYZER_VERSION

    @staticmethod
    def fold(text: str) -> str:
        nfkc = unicodedata.normalize("NFKC", text)
        nfd = unicodedata.normalize("NFD", nfkc)
        stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
        return stripped.lower()

    @classmethod
    def analyze(cls, text: str, max_term_bytes: int = 64) -> List[AnalyzedToken]:
        tokens: List[AnalyzedToken] = []
        for match in re.finditer(r"[a-zA-Z0-9\u00C0-\u024F]+(?:'[sS])?", text):
            raw = match.group(0)
            if raw.lower().endswith("'s") and len(raw) > 2:
                raw = raw[:-2]
            folded = cls.fold(raw)
            if not folded:
                continue
            # Truncate on UTF-8 code-point boundary
            encoded = folded.encode("utf-8")[:max_term_bytes]
            folded = encoded.decode("utf-8", errors="ignore")
            if folded:
                tokens.append(AnalyzedToken(term=folded, begin=match.start(), end=match.end()))
        return tokens

    @classmethod
    def tokenize(cls, text: str) -> List[str]:
        return [t.term for t in cls.analyze(text)]


def split_sentences(text: str) -> List[str]:
    """Abbreviation-aware sentence splitter (inspired by Osprey)."""
    if not text or not text.strip():
        return []
    raw_parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", text.strip())
    sentences: List[str] = []
    buf = ""
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        if buf:
            buf = f"{buf} {part}"
        else:
            buf = part
        if _ABBREV_RE.search(buf):
            continue
        sentences.append(buf)
        buf = ""
    if buf:
        sentences.append(buf)
    return sentences


def clean_academic_noise(text: str) -> str:
    """Clean citation brackets [1, 2], excessive whitespace, and stray URLs."""
    cleaned = re.sub(r"\[(?:\d+(?:\s*[-,]\s*\d+)*)\]", "", text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _count_tokens(text: str) -> int:
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, int(len(text.split()) * 1.3))


class SentenceBoundedChunker:
    """
    Sentence-aware, token-bounded chunker with tail merging, title grounding,
    and MD5 content-addressable deduplication.
    """

    def __init__(
        self,
        max_tokens: int = 300,
        overlap_tokens: int = 50,
        min_tail_words: int = 20,
    ) -> None:
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.min_tail_words = min_tail_words

    @staticmethod
    def detect_section(text: str) -> str:
        head = text[:200].lower()
        for sec in (
            "abstract", "introduction", "related work", "background",
            "methodology", "methods", "architecture", "experiments",
            "results", "evaluation", "discussion", "limitations",
            "conclusion", "references",
        ):
            if re.search(rf"\b{re.escape(sec)}\b", head):
                return sec.title()
        return "Body"

    def chunk_text(self, text: str) -> List[str]:
        cleaned = clean_academic_noise(text)
        if not cleaned:
            return []

        # Split by major section headers first
        sections: List[str] = []
        current_lines: List[str] = []
        for line in cleaned.splitlines():
            if _SECTION_SPLIT_RE.match(line.strip()) and current_lines:
                sections.append("\n".join(current_lines))
                current_lines = [line]
            else:
                current_lines.append(line)
        if current_lines:
            sections.append("\n".join(current_lines))

        all_chunks: List[str] = []
        for sec_text in sections:
            sentences = split_sentences(sec_text)
            if not sentences:
                continue

            current_sents: List[str] = []
            current_toks = 0

            for sent in sentences:
                sent_toks = _count_tokens(sent)
                # Window oversized single sentences
                if sent_toks > self.max_tokens:
                    if current_sents:
                        all_chunks.append(" ".join(current_sents))
                        current_sents = []
                        current_toks = 0
                    words = sent.split()
                    step = max(40, int(self.max_tokens * 0.7))
                    for i in range(0, len(words), step):
                        seg = " ".join(words[i : i + step + 20])
                        if seg:
                            all_chunks.append(seg)
                        if i + step + 20 >= len(words):
                            break
                    continue

                if current_toks + sent_toks > self.max_tokens and current_sents:
                    all_chunks.append(" ".join(current_sents))
                    # Sentence-aligned overlap
                    overlap_sents: List[str] = []
                    ov_toks = 0
                    for prev_s in reversed(current_sents):
                        pt = _count_tokens(prev_s)
                        if ov_toks + pt <= self.overlap_tokens:
                            overlap_sents.insert(0, prev_s)
                            ov_toks += pt
                        else:
                            break
                    current_sents = overlap_sents
                    current_toks = ov_toks

                current_sents.append(sent)
                current_toks += sent_toks

            if current_sents:
                tail = " ".join(current_sents)
                # Tail merging (Osprey): merge tiny trailing fragments (<20 words)
                if len(tail.split()) < self.min_tail_words and all_chunks:
                    all_chunks[-1] = f"{all_chunks[-1]} {tail}".strip()
                else:
                    all_chunks.append(tail)

        return all_chunks

    def chunk_pages(
        self,
        pages: List[Tuple[int, str, str]],
        doc_id: str,
        source_name: str,
        category: str = "Private Docs",
        deduplicate: bool = True,
    ) -> List[Dict[str, object]]:
        """
        Chunk pages of (page_num, page_text, extraction_method) into deduplicated
        chunk dicts with MD5 chunk_hash and title grounding text.
        """
        chunks: List[Dict[str, object]] = []
        seen_hashes: set[str] = set()
        chunk_idx = 0

        for page_num, page_text, extraction_method in pages:
            for seg in self.chunk_text(page_text):
                c_hash = hashlib.md5(seg.encode("utf-8")).hexdigest()
                if deduplicate and c_hash in seen_hashes:
                    continue
                seen_hashes.add(c_hash)
                chunk_idx += 1
                section = self.detect_section(seg)
                chunks.append(
                    {
                        "chunk_id": f"{doc_id}_c{chunk_idx}",
                        "doc_id": doc_id,
                        "source_name": source_name,
                        "category": category,
                        "section": section,
                        "page": page_num,
                        "chunk_index": chunk_idx,
                        "extraction_method": extraction_method,
                        "chunk_hash": c_hash,
                        "text": seg,
                        "grounded_text": f"[Document: {source_name} | Section: {section}] {seg}",
                    }
                )
        return chunks
