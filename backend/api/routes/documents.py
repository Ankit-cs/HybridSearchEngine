from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from src.storage.knowledge_hub import KnowledgeHubStore

router = APIRouter(prefix="/api/v1/documents", tags=["knowledge-hub"])

_hub_store: KnowledgeHubStore | None = None


def get_hub() -> KnowledgeHubStore:
    global _hub_store
    if _hub_store is None:
        _hub_store = KnowledgeHubStore()
    return _hub_store


@router.get("")
def list_documents():
    hub = get_hub()
    return {
        "documents": hub.list_documents(),
        "stats": hub.get_stats(),
    }


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    category: str = Form("Private Docs"),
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

    hub = get_hub()
    doc_meta = hub.ingest_file(file.filename, content, category=category)
    return {
        "document": doc_meta,
        "stats": hub.get_stats(),
    }


@router.delete("/{doc_id}")
def delete_document(doc_id: str):
    hub = get_hub()
    deleted = hub.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"deleted": doc_id, "stats": hub.get_stats()}
