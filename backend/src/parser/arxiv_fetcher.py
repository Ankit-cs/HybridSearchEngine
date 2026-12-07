"""Lightweight arXiv Atom API fetcher for Knowledge Hub ingestion with OpenAlex fallback."""

import json
import time
from typing import Any, Dict, List
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

ARXIV_API_URL = "https://export.arxiv.org/api/query"
OPENALEX_API_URL = "https://api.openalex.org/works"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def _reconstruct_openalex_abstract(inv_index: Dict[str, List[int]] | None) -> str:
    if not inv_index:
        return ""
    max_pos = max((pos for positions in inv_index.values() for pos in positions), default=-1)
    if max_pos < 0:
        return ""
    words = [""] * (max_pos + 1)
    for word, positions in inv_index.items():
        for pos in positions:
            if 0 <= pos <= max_pos:
                words[pos] = word
    return " ".join(w for w in words if w).strip()


def _fetch_openalex_fallback(query: str, max_results: int = 5, start: int = 0) -> List[Dict[str, Any]]:
    per_page = max(1, min(max_results, 200))
    page_num = max(1, (start // per_page) + 1)
    params = urllib.parse.urlencode(
        {
            "search": query.strip(),
            "per-page": per_page,
            "page": page_num,
            "filter": "has_abstract:true",
        }
    )
    req = urllib.request.Request(
        f"{OPENALEX_API_URL}?{params}",
        headers={"User-Agent": "Docudex-HybridSearchEngine/2.0 (mailto:support@docudex.local)"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))

    papers: List[Dict[str, Any]] = []
    for work in data.get("results", []):
        title = " ".join((work.get("title") or "Untitled").split())
        summary = _reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
        if not summary:
            continue
        oa_id = str(work.get("id") or "").rsplit("/", 1)[-1] or title[:24]
        authors = [
            a.get("author", {}).get("display_name", "").strip()
            for a in (work.get("authorships") or [])[:8]
            if a.get("author", {}).get("display_name")
        ]
        papers.append(
            {
                "arxiv_id": oa_id,
                "title": title,
                "summary": summary,
                "authors": authors,
                "published": str(work.get("publication_date") or "")[:10],
                "url": str(work.get("doi") or work.get("id") or ""),
            }
        )
    return papers


def fetch_arxiv_papers(
    query: str,
    max_results: int = 3,
    max_retries: int = 2,
    start: int = 0,
) -> List[Dict[str, Any]]:
    """Fetch paper metadata and abstracts from arXiv, falling back to OpenAlex on failure."""
    params = urllib.parse.urlencode(
        {
            "search_query": f"all:{query.strip()}",
            "start": max(0, start),
            "max_results": max(1, min(max_results, 200)),
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
    )
    url = f"{ARXIV_API_URL}?{params}"

    xml_bytes: bytes = b""
    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Docudex-HybridSearchEngine/2.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                xml_bytes = resp.read()
            break
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in RETRYABLE_STATUS and attempt < max_retries - 1:
                time.sleep(2.0 * (2 ** attempt))
                continue
        except Exception as exc:
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(2.0 * (2 ** attempt))
                continue

    if not xml_bytes:
        try:
            return _fetch_openalex_fallback(query, max_results=max_results, start=start)
        except Exception as oa_exc:
            msg = str(last_err) or type(last_err).__name__ if last_err else "Unknown error"
            raise RuntimeError(f"arXiv ({msg}) and OpenAlex ({oa_exc}) both failed") from oa_exc

    root = ET.fromstring(xml_bytes)
    papers: List[Dict[str, Any]] = []
    for entry in root.findall("atom:entry", ATOM_NS):
        title_el = entry.find("atom:title", ATOM_NS)
        summary_el = entry.find("atom:summary", ATOM_NS)
        id_el = entry.find("atom:id", ATOM_NS)
        published_el = entry.find("atom:published", ATOM_NS)

        title = " ".join((title_el.text or "Untitled").split()) if title_el is not None else "Untitled"
        summary = " ".join((summary_el.text or "").split()) if summary_el is not None else ""
        arxiv_url = (id_el.text or "").strip() if id_el is not None else ""
        published = (published_el.text or "")[:10] if published_el is not None else ""
        authors = [
            a.find("atom:name", ATOM_NS).text.strip()
            for a in entry.findall("atom:author", ATOM_NS)
            if a.find("atom:name", ATOM_NS) is not None and a.find("atom:name", ATOM_NS).text
        ]
        arxiv_id = arxiv_url.rsplit("/", 1)[-1] if arxiv_url else title[:24]
        papers.append(
            {
                "arxiv_id": arxiv_id,
                "title": title,
                "summary": summary,
                "authors": authors,
                "published": published,
                "url": arxiv_url,
            }
        )
    return papers
