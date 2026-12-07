from fastapi import APIRouter
from api.routes.documents import get_hub

router = APIRouter(prefix="/api/v1", tags=["graph"])


@router.get("/graph")
def get_graph_data(kb_id: str = "default"):
    hub = get_hub(kb_id)
    if hub.get_stats()["total_documents"] == 0:
        return {"nodes": [], "edges": []}
    return hub.build_concept_graph()
