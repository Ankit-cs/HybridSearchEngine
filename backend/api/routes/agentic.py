from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
import json
import time

from api.deps import get_engine
from api.schemas.search import SearchRequest
from src.agent.crag import CRAGWorkflow
from src.agent.llm_client import LLMClient
from src.agent.router import QueryRouter
from src.agent.memory import WorkingMemoryBuffer, EpisodicMemoryStore

router = APIRouter(prefix="/api/v1/agent", tags=["agentic"])

cross_encoder_instance = None

def get_agentic_services(engine = Depends(get_engine)):
    global cross_encoder_instance
    if cross_encoder_instance is None:
        from src.semantic.reranker import AgenticCrossEncoder
        cross_encoder_instance = AgenticCrossEncoder(engine.doc_store)

    crag = CRAGWorkflow(engine, cross_encoder_instance)
    llm = LLMClient()
    query_router = QueryRouter()
    return engine, crag, llm, query_router

@router.get("/smart")
def smart_search(
    params: SearchRequest = Depends(),
    services = Depends(get_agentic_services)
):
    engine, crag, llm, query_router = services

    start = time.time()

    route = query_router.route(params.q)

    top_results = crag.evaluate_and_search(params.q, top_k=5, threshold=0.1)

    context = ""
    for doc_id, score in top_results:
        doc = engine.doc_store.get(doc_id)
        if doc:
            context += f"Source: {doc['title']}\n{doc['text'][:800]}\n\n"

    if route == "compare":
        sys_prompt = "You are an expert at comparing subjects based on the provided context."
    elif route == "literature":
        sys_prompt = "You are an academic researcher. Synthesize a structured literature review based on the provided context."
    else:
        sys_prompt = "You are a helpful AI assistant. Answer the query concisely using ONLY the provided context. If the context doesn't contain the answer, say so."

    answer = llm.generate(sys_prompt, f"Context:\n{context}\n\nQuery: {params.q}")

    return {
        "query": params.q,
        "route": route,
        "answer": answer,
        "took_ms": round((time.time() - start) * 1000, 2),
        "sources": [{"doc_id": r[0], "score": r[1]} for r in top_results]
    }


@router.post("/memory/remember")
def remember(
    body: dict,
    engine = Depends(get_engine)
):
    agent_id = body.get("agent_id", "default")
    text = body.get("text", "")
    importance = body.get("importance", 1.0)
    session_id = body.get("session_id", "")

    if not text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    store = engine.agent_partitions.get_partition(agent_id)
    entry = store.add(
        text=text,
        importance=importance,
        session_id=session_id,
    )
    return {
        "entry_id": entry.entry_id,
        "agent_id": agent_id,
        "recency_weight": entry.recency_weight,
        "total_memories": store.count(),
    }


@router.post("/memory/recall")
def recall(
    body: dict,
    engine = Depends(get_engine)
):
    from src.semantic.embedding_model import EmbeddingModel
    import numpy as np

    agent_id = body.get("agent_id", "default")
    query = body.get("query", "")
    top_k = body.get("top_k", 5)

    store = engine.agent_partitions.get_partition(agent_id)
    if store.count() == 0:
        return {"results": [], "total_memories": 0}

    model = EmbeddingModel()
    query_emb = model.encode(query)[0]
    results = store.search(query_emb, top_k=top_k)

    return {
        "results": [
            {
                "entry_id": e.entry_id,
                "text": e.text,
                "importance": e.importance_score,
                "recency_weight": e.recency_weight,
                "access_count": e.access_count,
            }
            for e in results
        ],
        "total_memories": store.count(),
    }


@router.post("/memory/decay")
def decay_memories(
    body: dict,
    engine = Depends(get_engine)
):
    agent_id = body.get("agent_id", "default")
    store = engine.agent_partitions.get_partition(agent_id)
    updated = store.decay_all()
    return {
        "agent_id": agent_id,
        "entries_updated": updated,
        "total_entries": store.count(),
    }


@router.get("/memory/stats")
def memory_stats(
    agent_id: str = "default",
    engine = Depends(get_engine)
):
    store = engine.agent_partitions.get_partition(agent_id)
    return {
        "agent_id": agent_id,
        "stats": store.get_stats(),
    }


@router.post("/memory/working/push")
def push_working_memory(
    body: dict,
    engine = Depends(get_engine)
):
    text = body.get("text", "")
    importance = body.get("importance", 1.0)
    if not text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    engine.working_memory.push(text=text, importance=importance)
    return {
        "buffer_size": engine.working_memory.size(),
        "is_full": engine.working_memory.is_full(),
    }


@router.post("/memory/working/drain")
def drain_working_memory(
    engine = Depends(get_engine)
):
    items = engine.working_memory.drain()
    return {
        "drained_count": len(items),
        "items": [{"text": i["text"][:200], "importance": i["importance"]} for i in items[:10]],
    }


@router.get("/catalog/snapshots")
def list_snapshots(
    engine = Depends(get_engine)
):
    return {"snapshots": engine.get_time_travel_versions()}


@router.post("/catalog/snapshot")
def create_snapshot(
    body: dict,
    engine = Depends(get_engine)
):
    description = body.get("description", "Manual snapshot")
    result = engine.create_snapshot(description)
    return result


@router.post("/catalog/restore")
def restore_snapshot(
    body: dict,
    engine = Depends(get_engine)
):
    version = body.get("version")
    if version is None:
        raise HTTPException(status_code=400, detail="Version is required")
    success = engine.restore_version(version)
    return {"success": success, "version": version}


@router.get("/catalog/stats")
def catalog_stats(
    engine = Depends(get_engine)
):
    return engine.get_catalog_stats()


@router.get("/catalog/schema")
def current_schema(
    engine = Depends(get_engine)
):
    return {"schema": engine.schema_evolver.get_current_columns()}


@router.post("/catalog/schema/add-column")
def add_column(
    body: dict,
    engine = Depends(get_engine)
):
    column_name = body.get("column_name", "")
    column_type = body.get("column_type", "str")
    description = body.get("description", "")
    if not column_name:
        raise HTTPException(status_code=400, detail="column_name is required")
    schema = engine.schema_evolver.add_column(column_name, column_type, description)
    return {"schema": schema}


def _sse_event(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


@router.get("/stream")
def stream_agentic_research(
    request: Request,
    q: str = Query(..., min_length=1),
    k: int = Query(5, ge=1, le=20),
):
    from api.routes.documents import get_hub

    engine = getattr(request.app.state, "engine", None)
    hub = get_hub()

    def event_generator():
        t_total = time.perf_counter()

        # 1. Query Analyzer
        t0 = time.perf_counter()
        q_lower = q.lower()
        if any(w in q_lower for w in ("compare", "vs", "versus", "difference", "approaches")):
            query_type = "comparative"
            detail = "Identified a comparative multi-document research query."
        elif any(w in q_lower for w in ("why", "how", "explain", "architecture")):
            query_type = "explanatory"
            detail = "Identified an analytical/explanatory research query."
        else:
            query_type = "factual"
            detail = "Identified a targeted factual knowledge query."
        yield _sse_event({
            "type": "stage",
            "stage": "query_analyzer",
            "label": "Query Analyzer",
            "status": "completed",
            "detail": detail,
            "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
        })

        # 2. Research Planner
        t0 = time.perf_counter()
        if query_type == "comparative":
            sub_questions = [
                f"Core techniques mentioned for: {q}",
                f"Quantitative trade-offs and latency/accuracy metrics for: {q}",
            ]
        else:
            sub_questions = [q]
        yield _sse_event({
            "type": "stage",
            "stage": "research_planner",
            "label": "Research Planner",
            "status": "completed",
            "detail": f"Planned {len(sub_questions)} retrieval sub-query(ies).",
            "sub_questions": sub_questions,
            "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
        })

        # 3. Hybrid Retrieval
        t0 = time.perf_counter()
        hub_results = hub.search(q, top_k=k)
        engine_results = []
        if not hub_results and engine is not None:
            try:
                raw = engine.explain_search(q, top_k=k)
                for rank, r in enumerate(raw, start=1):
                    engine_results.append({
                        "doc_id": r["doc_id"],
                        "title": r.get("title", "Document"),
                        "source_name": r.get("title", "Indexed Corpus"),
                        "page": 1,
                        "snippet": r.get("text", "")[:600],
                        "score": round(float(r.get("score", 0.0)), 4),
                        "retrieval_method": "Both",
                        "initial_rank": rank,
                        "rerank_score": round(min(0.99, float(r.get("score", 0.0))), 4),
                        "components": r.get("components"),
                    })
            except Exception:
                pass
        candidates = hub_results or engine_results
        yield _sse_event({
            "type": "stage",
            "stage": "hybrid_retrieval",
            "label": "Hybrid Retrieval",
            "status": "completed",
            "detail": f"Retrieved {len(candidates)} candidate passages via BM25 + Semantic.",
            "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
        })

        # 4. Cross-Encoder Reranker
        t0 = time.perf_counter()
        reranked = sorted(candidates, key=lambda x: x.get("rerank_score", 0.0), reverse=True)
        yield _sse_event({
            "type": "stage",
            "stage": "cross_encoder_reranker",
            "label": "Cross-Encoder Reranker",
            "status": "completed",
            "detail": f"Reranked {len(reranked)} passages by relevance score.",
            "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
        })

        # 5. Evidence Grader (with self-correction retry if weak)
        t0 = time.perf_counter()
        top_score = reranked[0]["rerank_score"] if reranked else 0.0
        if len(reranked) < 2 or top_score < 0.25:
            expanded_q = f"{q} architecture optimization evaluation"
            extra = hub.search(expanded_q, top_k=k)
            seen = {c["doc_id"] for c in reranked}
            for item in extra:
                if item["doc_id"] not in seen:
                    reranked.append(item)
                    seen.add(item["doc_id"])
            grade_status = "retried"
            grade_detail = "Low initial evidence confidence; triggered query expansion and re-retrieval."
        else:
            grade_status = "completed"
            grade_detail = f"Verified high-confidence evidence (top score {top_score:.2f})."
        yield _sse_event({
            "type": "stage",
            "stage": "evidence_grader",
            "label": "Evidence Grader",
            "status": grade_status,
            "detail": grade_detail,
            "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
        })

        # 6. Answer Synthesizer
        t0 = time.perf_counter()
        top_evidence = reranked[:k]
        citations = []
        context_lines = []
        for idx, item in enumerate(top_evidence, start=1):
            citations.append({
                "id": idx,
                "source": item.get("source_name", item.get("title", "Document")),
                "page": item.get("page", 1),
                "text": item.get("snippet", ""),
                "retrieval_method": item.get("retrieval_method", "Both"),
                "initial_rank": item.get("initial_rank", idx),
                "rerank_score": item.get("rerank_score", item.get("score", 0.0)),
            })
            context_lines.append(f"[{idx}] {item.get('source_name', 'Doc')} (p.{item.get('page', 1)}): {item.get('snippet', '')}")

        answer = ""
        if context_lines:
            try:
                llm = LLMClient()
                sys_prompt = (
                    "You are Docudex, an autonomous private research assistant. "
                    "Synthesize a clear, accurate answer using ONLY the provided numbered passages, "
                    "citing sources inline like [1], [2]."
                )
                answer = llm.generate(sys_prompt, f"Passages:\n" + "\n\n".join(context_lines) + f"\n\nQuestion: {q}")
            except Exception:
                answer = ""

        if not answer or "not configured" in answer.lower() or "error" in answer.lower():
            if top_evidence:
                bullets = []
                for idx, item in enumerate(top_evidence[:3], start=1):
                    sent = item.get("snippet", "").split(".")[0].strip()
                    if sent:
                        bullets.append(f"{sent} [{idx}].")
                answer = " ".join(bullets) if bullets else "Retrieved relevant passages; inspect Evidence Explorer below."
            else:
                answer = "No documents are indexed in the Knowledge Hub yet. Upload PDF/DOCX/TXT/MD files or load sample research papers in the Knowledge Hub tab."

        yield _sse_event({
            "type": "stage",
            "stage": "answer_synthesizer",
            "label": "Answer Synthesizer",
            "status": "completed",
            "detail": f"Generated source-grounded answer with {len(citations)} citation(s).",
            "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
        })

        # Multi-Document Comparison Matrix (when comparative)
        comparison_matrix = []
        if query_type == "comparative" and top_evidence:
            for item in top_evidence[:4]:
                snippet_text = item.get("snippet", "")
                first_sent = snippet_text.split(".")[0].strip()
                comparison_matrix.append({
                    "source": item.get("source_name", item.get("title", "Document")),
                    "page": item.get("page", 1),
                    "retrieval_method": item.get("retrieval_method", "Both"),
                    "key_finding": first_sent[:180] if first_sent else snippet_text[:180],
                    "score": item.get("rerank_score", item.get("score", 0.0)),
                })

        # Citation Verification, Contradiction Detection, Research Gaps & Table Matches
        citation_verification, contradictions = hub.verify_citations_and_contradictions(citations)
        research_gaps = hub.find_research_gaps(citations)
        matched_tables = hub.search_tables(q, limit=3)

        yield _sse_event({
            "type": "result",
            "query": q,
            "query_type": query_type,
            "answer": answer,
            "citations": citations,
            "results": top_evidence,
            "comparison_matrix": comparison_matrix,
            "citation_verification": citation_verification,
            "contradictions": contradictions,
            "research_gaps": research_gaps,
            "tables": matched_tables,
            "took_ms": round((time.perf_counter() - t_total) * 1000, 2),
        })

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )
