import csv
import io
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel
from src.parser.arxiv_fetcher import fetch_arxiv_papers
from src.storage.knowledge_hub import KnowledgeHubStore

router = APIRouter(prefix="/api/v1/documents", tags=["knowledge-hub"])

_hub_stores: dict[str, KnowledgeHubStore] = {}


def get_hub(kb_id: str = "default") -> KnowledgeHubStore:
    safe_kb = "".join(c for c in kb_id if c.isalnum() or c in ("-", "_")) or "default"
    if safe_kb not in _hub_stores:
        from src.utils.config import DATA_DIR
        path = DATA_DIR / ("knowledge_hub.json" if safe_kb == "default" else f"knowledge_hub_{safe_kb}.json")
        _hub_stores[safe_kb] = KnowledgeHubStore(store_path=path, kb_id=safe_kb)
    return _hub_stores[safe_kb]


@router.get("")
def list_documents(kb_id: str = "default"):
    hub = get_hub(kb_id)
    return {
        "kb_id": kb_id,
        "documents": hub.list_documents(),
        "failed_ingestions": getattr(hub, "failed_ingestions", []),
        "stats": hub.get_stats(),
    }


@router.get("/analytics")
def get_corpus_analytics(kb_id: str = "default"):
    hub = get_hub(kb_id)
    return hub.get_analytics()


@router.get("/gap-map")
def get_research_gap_map(kb_id: str = "default"):
    hub = get_hub(kb_id)
    return hub.get_research_gap_map()


@router.get("/audit-log")
def get_audit_log(kb_id: str = "default", limit: int = 50):
    import json
    hub = get_hub(kb_id)
    if not hub.audit_log_path.exists():
        return {"events": []}
    lines = hub.audit_log_path.read_text(encoding="utf-8").splitlines()
    events = [json.loads(line) for line in lines[-limit:] if line.strip()]
    return {"events": list(reversed(events))}


class UrlIngestRequest(BaseModel):
    url: str
    category: str = "Web Sources"
    kb_id: str = "default"


@router.post("/url")
def ingest_from_url(body: UrlIngestRequest):
    """Fault-tolerant public URL ingestion with basic SSRF safety checks."""
    import re
    import urllib.parse
    import urllib.request

    parsed = urllib.parse.urlparse(body.url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise HTTPException(status_code=400, detail="Invalid http/https URL")
    host = (parsed.hostname or "").lower()
    if host in ("localhost", "127.0.0.1", "0.0.0.0", "::1") or host.startswith("169.254."):
        raise HTTPException(status_code=400, detail="Local/private network URLs are blocked")

    try:
        req = urllib.request.Request(body.url.strip(), headers={"User-Agent": "Docudex-Bot/1.0"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            raw_html = resp.read().decode("utf-8", errors="ignore")
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"URL fetch failed: {exc}")

    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw_html, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        raise HTTPException(status_code=422, detail="No readable text extracted from URL")

    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", parsed.netloc + parsed.path)[:48].strip("_") or "webpage"
    hub = get_hub(body.kb_id)
    doc_meta = hub.ingest_file(f"{slug}.txt", text.encode("utf-8"), category=body.category)
    return {"document": doc_meta, "stats": hub.get_stats()}


@router.get("/stats/csv")
def export_stats_csv():
    hub = get_hub()
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=["doc_id", "filename", "file_type", "category", "total_chunks", "total_tables", "size_bytes", "status"],
    )
    writer.writeheader()
    for doc in hub.list_documents():
        writer.writerow({
            "doc_id": doc.get("doc_id", ""),
            "filename": doc.get("filename", ""),
            "file_type": doc.get("file_type", ""),
            "category": doc.get("category", "Private Docs"),
            "total_chunks": doc.get("total_chunks", 0),
            "total_tables": doc.get("total_tables", 0),
            "size_bytes": doc.get("size_bytes", 0),
            "status": doc.get("status", "indexed"),
        })
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="docudex_corpus_stats.csv"'},
    )


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    category: str = Form("Private Docs"),
    kb_id: str = Form("default"),
    deep_ocr: bool = Form(False),
    preferred_ocr: str | None = Form(None),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")

    allowed = (".pdf", ".docx", ".txt", ".md", ".markdown", ".html", ".htm")
    if not file.filename.lower().endswith(allowed):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {', '.join(allowed)}",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    hub = get_hub(kb_id)
    doc_meta = hub.ingest_file(
        file.filename,
        content,
        category=category,
        deep_ocr=deep_ocr,
        preferred_ocr=preferred_ocr,
    )
    return {
        "document": doc_meta,
        "stats": hub.get_stats(),
    }


@router.post("/{doc_id}/pages/{page_number}/reocr")
def reocr_document_page(
    doc_id: str,
    page_number: int,
    kb_id: str = "default",
    preferred_ocr: str | None = None,
):
    hub = get_hub(kb_id)
    res = hub.reocr_page(doc_id, page_number, preferred_ocr=preferred_ocr)
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=res.get("reason", "Re-OCR failed"))
    return res


@router.delete("/{doc_id}")
def delete_document(doc_id: str, kb_id: str = "default"):
    hub = get_hub(kb_id)
    deleted = hub.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"deleted": doc_id, "stats": hub.get_stats()}


class ArxivImportRequest(BaseModel):
    query: str
    max_results: int = 3
    start: int = 0
    category: str = "Research"
    kb_id: str = "default"


@router.post("/arxiv")
def import_from_arxiv(body: ArxivImportRequest):
    if not body.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    try:
        papers = fetch_arxiv_papers(body.query, max_results=body.max_results, start=body.start)
    except Exception as exc:
        msg = str(exc) or type(exc).__name__
        raise HTTPException(status_code=502, detail=f"arXiv fetch failed: {msg}")

    hub = get_hub(body.kb_id)
    imported = []
    for p in papers:
        safe_id = p["arxiv_id"].replace("/", "_")
        content = (
            f"Title: {p['title']}\n"
            f"Authors: {', '.join(p['authors'])}\n"
            f"Published: {p['published']}\n"
            f"URL: {p['url']}\n\n"
            f"Abstract\n{p['summary']}\n"
        ).encode("utf-8")
        doc_meta = hub.ingest_file(
            f"arxiv_{safe_id}.txt",
            content,
            category=body.category,
            skip_faiss_warm=True,
            skip_cache_rebuild=True,
        )
        imported.append(doc_meta)

    if imported:
        hub.finalize_batch()

    return {
        "imported_count": len(imported),
        "documents": imported,
        "stats": hub.get_stats(),
    }
