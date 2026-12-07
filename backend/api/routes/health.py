from fastapi import APIRouter
from api.routes.documents import get_hub
from src.agent.ollama_client import is_ollama_available

router = APIRouter(prefix="/api/v1", tags=["health"])


@router.get("/health")
def health_check():
    hub = get_hub()
    stats = hub.get_stats()
    return {
        "status": "ok",
        "knowledge_hub": stats,
        "faiss_ready": hub._faiss_index is not None,
        "ollama_available": is_ollama_available(),
    }
