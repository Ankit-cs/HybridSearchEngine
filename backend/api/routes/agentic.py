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
    kb_id: str = Query("default"),
):
    from api.routes.documents import get_hub
    from src.agent.grounding import (
        build_extract_only_answer_card,
        format_safe_source_block,
        truncate_context_to_budget,
    )
    from src.query.query_pipeline import QueryUnderstanding
    from src.storage.knowledge_hub import STOPWORDS, _tokenize

    engine = getattr(request.app.state, "engine", None)
    hub = get_hub(kb_id)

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

        # 3. Hybrid Retrieval (executes all planned sub_questions)
        t0 = time.perf_counter()
        hub_results: list = []
        seen_cids: set = set()
        for sub_q in sub_questions:
            for item in hub.search(sub_q, top_k=k, enable_rerank=False):
                if item["doc_id"] not in seen_cids:
                    seen_cids.add(item["doc_id"])
                    hub_results.append(item)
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

        # 4. Cross-Encoder Reranker (budget-bounded neural + proper-case alignment)
        t0 = time.perf_counter()
        reranked, rerank_tel = hub.reranker.rerank(q, candidates, use_neural=True)
        yield _sse_event({
            "type": "stage",
            "stage": "cross_encoder_reranker",
            "label": "Cross-Encoder Reranker",
            "status": "completed",
            "detail": f"Reranked {len(reranked)} passages ({rerank_tel.get('mode', 'heuristic')}).",
            "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
        })

        # 5. Evidence Grader (PRF + Entity self-correction retry if weak)
        t0 = time.perf_counter()
        top_score = reranked[0]["rerank_score"] if reranked else 0.0
        if len(reranked) < 2 or top_score < 0.25:
            prf_terms = QueryUnderstanding.prf_expand_terms(
                _tokenize(q),
                [_tokenize(r.get("snippet", "")) for r in reranked[:3]],
                STOPWORDS,
                fb_terms=3,
            )
            exp_q, _ = QueryUnderstanding.expand_query_terms(q)
            expanded_q = f"{exp_q} {' '.join(prf_terms)}".strip()
            extra = hub.search(expanded_q, top_k=k)
            seen = {c["doc_id"] for c in reranked}
            for item in extra:
                if item["doc_id"] not in seen:
                    reranked.append(item)
                    seen.add(item["doc_id"])
            grade_status = "retried"
            grade_detail = f"Low initial confidence; triggered PRF/entity expansion ({', '.join(prf_terms) or 'domain'})."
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

        # 6. Answer Synthesizer (token-budgeted + <source> prompt injection guard)
        t0 = time.perf_counter()
        top_evidence = truncate_context_to_budget(reranked[:k], max_tokens=3000)
        citations = []
        context_lines = []
        injection_warnings = 0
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
            safe_block, warn = format_safe_source_block(
                idx,
                str(item.get("source_name", "Doc")),
                int(item.get("page", 1)),
                str(item.get("snippet", "")),
            )
            if warn:
                injection_warnings += 1
            context_lines.append(safe_block)

        answer_parts = []
        inference_telemetry = {
            "ttft_ms": 0.0,
            "tokens_per_sec": 0.0,
            "total_tokens": 0,
            "engine": "local-extractive",
            "context_tokens_used": sum(len(line.split()) for line in context_lines),
            "context_token_budget": 3000,
        }
        if context_lines:
            llm = LLMClient()
            sys_prompt = (
                "You are Docudex, an autonomous private research assistant. "
                "Synthesize a clear, accurate answer using ONLY the provided numbered passages, "
                "citing sources inline like [1], [2]."
            )
            user_prompt = "Passages:\n" + "\n\n".join(context_lines) + f"\n\nQuestion: {q}"
            for tok, tel in llm.stream_generate(sys_prompt, user_prompt):
                answer_parts.append(tok)
                inference_telemetry.update(tel)
                yield _sse_event({"type": "token", "token": tok, "telemetry": inference_telemetry})
            answer = "".join(answer_parts).strip()
        else:
            answer = "No documents are indexed in the Knowledge Hub yet. Upload PDF/DOCX/TXT/MD files in the Knowledge Hub tab."

        yield _sse_event({
            "type": "stage",
            "stage": "answer_synthesizer",
            "label": "Answer Synthesizer",
            "status": "completed",
            "detail": f"Streamed {inference_telemetry['total_tokens']} tokens (TTFT {inference_telemetry['ttft_ms']}ms).",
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

        # Citation Verification, Contradiction Detection, AnswerCard, Research Gaps & Table Matches
        citation_verification, contradictions = hub.verify_citations_and_contradictions(citations, answer=answer)
        answer_card = build_extract_only_answer_card(q, top_evidence)
        research_gaps = hub.find_research_gaps(citations)
        matched_tables = hub.search_tables(q, limit=3)

        yield _sse_event({
            "type": "result",
            "query": q,
            "kb_id": kb_id,
            "query_type": query_type,
            "answer": answer,
            "answer_card": answer_card,
            "injection_warnings": injection_warnings,
            "citations": citations,
            "results": top_evidence,
            "comparison_matrix": comparison_matrix,
            "citation_verification": citation_verification,
            "contradictions": contradictions,
            "research_gaps": research_gaps,
            "tables": matched_tables,
            "inference_telemetry": inference_telemetry,
            "took_ms": round((time.perf_counter() - t_total) * 1000, 2),
        })

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )
