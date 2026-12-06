import json
import re
import time
from fastapi import APIRouter, Depends, HTTPException, Request
from api.routes.documents import get_hub
from api.schemas.search import SearchRequest
from src.agent.llm_client import LLMClient

router = APIRouter(prefix="/api/v1", tags=["generate"])


@router.get("/search/generate")
def generate_answer(
    request: Request,
    params: SearchRequest = Depends(),
):
    start = time.time()
    if not params.q.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    hub = get_hub()
    hub_hits = hub.search(params.q, top_k=5)
    citations = []
    context_parts = []

    if hub_hits:
        for idx, hit in enumerate(hub_hits, start=1):
            citations.append({
                "id": str(idx),
                "source": f"{hit['source_name']} — Page {hit['page']}",
                "page": hit["page"],
                "text": hit["snippet"],
                "retrieval_method": hit.get("retrieval_method", "Both"),
                "initial_rank": hit.get("initial_rank", idx),
                "rerank_score": hit.get("rerank_score", hit.get("score", 0.0)),
            })
            context_parts.append(f"[{idx}] {hit['source_name']} (Page {hit['page']}): {hit['snippet']}")
        context = "\n\n".join(context_parts)
    else:
        engine = getattr(request.app.state, "engine", None)
        context = engine.search_as_context(params.q, top_k=5, max_tokens=3000) if engine else ""

    raw_response = ""
    if context:
        try:
            llm = LLMClient()
            system_prompt = (
                "You are Docudex, an AI research assistant. Read the provided context chunks "
                "and synthesize a direct, comprehensive answer using inline citations [1], [2]. "
                "Respond ONLY with valid JSON:\n"
                '{"answer": "Your answer with [1].", "citations": [{"id": "1", "source": "Document Title", "text": "Snippet..."}]}'
            )
            raw_response = llm.generate(system_prompt, f"Context:\n{context}\n\nQuery: {params.q}")
        except Exception:
            raw_response = ""

    parsed_answer = None
    if raw_response and "not configured" not in raw_response.lower():
        try:
            clean_json = re.sub(r"```(?:json)?\s*", "", raw_response).strip("`").strip()
            parsed_answer = json.loads(clean_json)
        except Exception:
            parsed_answer = {"answer": raw_response, "citations": citations}

    if not parsed_answer:
        if hub_hits:
            summary_sents = []
            for idx, hit in enumerate(hub_hits[:3], start=1):
                first_sent = hit["snippet"].split(".")[0].strip()
                if first_sent:
                    summary_sents.append(f"{first_sent} [{idx}].")
            answer_text = " ".join(summary_sents)
        else:
            answer_text = "No matching documents found in Knowledge Hub. Upload documents or load sample papers to synthesize answers."
        parsed_answer = {"answer": answer_text, "citations": citations}

    return {
        "query": params.q,
        "answer": parsed_answer.get("answer", ""),
        "citations": parsed_answer.get("citations") or citations,
        "took_ms": round((time.time() - start) * 1000, 2),
    }
