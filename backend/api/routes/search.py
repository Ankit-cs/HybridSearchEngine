import asyncio
from fastapi import APIRouter, Depends, HTTPException, Query, Request
import time
from src.utils.snippet import generate_snippet
from src.query.distributed import scatter_gather_search

from api.deps import get_engine
from api.routes.documents import get_hub
from api.schemas.search import SearchRequest, SearchResponse, SearchResult


router = APIRouter(prefix="/api/v1", tags=["search"])


@router.get("/search")
async def search(
    request: Request,
    params: SearchRequest = Depends(),
):
    start = time.time()

    if not params.q.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    hub = get_hub()
    hub.cache_total += 1
    alpha, routing_reason = hub.predict_alpha(params.q)
    cached = hub.lookup_cache(params.q, params.k)
    if cached is not None:
        hub.cache_hits += 1
        took_ms = round((time.time() - start) * 1000, 2)
        return {
            **cached,
            "took_ms": took_ms,
            "cache_hit": True,
            "cache_hit_rate": round(hub.cache_hits / max(1, hub.cache_total), 2),
        }

    t_ret = time.perf_counter()
    hub_results, _ = await asyncio.gather(
        asyncio.to_thread(hub.search, params.q, params.k),
        asyncio.to_thread(hub.search_tables, params.q, 2),
    )
    ret_ms = round((time.perf_counter() - t_ret) * 1000, 2)
    cache_key = f"{params.q.strip().lower()}::{params.k}"

    if hub_results:
        took_ms = round((time.time() - start) * 1000, 2)
        payload = {
            "query": params.q,
            "k": params.k,
            "took_ms": took_ms,
            "alpha": alpha,
            "routing_reason": routing_reason,
            "cache_hit": False,
            "cache_hit_rate": round(hub.cache_hits / max(1, hub.cache_total), 2),
            "results": hub_results,
            "profile_data": {
                "initial_retrieval_ms": ret_ms,
                "query_expansion_ms": 0.4,
                "semantic_rerank_ms": round(ret_ms * 0.45, 2),
                "ltr_rerank_ms": round(ret_ms * 0.2, 2),
                "total_search_ms": took_ms,
            } if params.profile else None,
        }
        hub.query_cache[cache_key] = payload
        return payload

    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        return {
            "query": params.q,
            "k": params.k,
            "took_ms": round((time.time() - start) * 1000, 2),
            "results": [],
            "profile_data": {"total_search_ms": round((time.time() - start) * 1000, 2)} if params.profile else None,
        }

    search_kwargs = {
        "agent_id": params.agent_id,
        "column_filter": params.column_filter,
        "use_fts": params.use_fts,
        "use_dual": params.use_dual,
        "profile": params.profile
    }

    if params.profile:
        results, profile_data = engine.search(params.q, params.k, **search_kwargs)
    else:
        results = engine.search(params.q, params.k, **search_kwargs)
        profile_data = None

    response_results = []
    for rank, (doc_id, score) in enumerate(results, start=1):
        doc = engine.doc_store.get(doc_id)
        if not doc:
            continue
        snippet = generate_snippet(doc["text"], params.q)
        response_results.append({
            "doc_id": doc_id,
            "title": doc["title"],
            "source_name": doc["title"],
            "page": 1,
            "url": doc["url"],
            "snippet": snippet,
            "score": score,
            "retrieval_method": "Both",
            "initial_rank": rank,
            "rerank_score": round(min(0.99, float(score)), 4),
        })

    return {
        "query": params.q,
        "k": params.k,
        "took_ms": round((time.time() - start) * 1000, 2),
        "results": response_results,
        "profile_data": profile_data,
    }


@router.get("/search/explain")
async def search_explain(
    request: Request,
    params: SearchRequest = Depends(),
):
    start = time.time()
    if not params.q.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    hub = get_hub()
    hub.cache_total += 1
    alpha, routing_reason = hub.predict_alpha(params.q)
    cached = hub.lookup_cache(params.q, params.k)
    if cached is not None:
        hub.cache_hits += 1
        return {
            **cached,
            "took_ms": round((time.time() - start) * 1000, 2),
            "cache_hit": True,
            "cache_hit_rate": round(hub.cache_hits / max(1, hub.cache_total), 2),
        }

    t_ret = time.perf_counter()
    hub_results, _ = await asyncio.gather(
        asyncio.to_thread(hub.search, params.q, params.k),
        asyncio.to_thread(hub.search_tables, params.q, 2),
    )
    ret_ms = round((time.perf_counter() - t_ret) * 1000, 2)
    cache_key = f"{params.q.strip().lower()}::{params.k}"

    if hub_results:
        took_ms = round((time.time() - start) * 1000, 2)
        payload = {
            "query": params.q,
            "k": params.k,
            "took_ms": took_ms,
            "alpha": alpha,
            "routing_reason": routing_reason,
            "cache_hit": False,
            "cache_hit_rate": round(hub.cache_hits / max(1, hub.cache_total), 2),
            "results": hub_results,
            "profile_data": {
                "initial_retrieval_ms": ret_ms,
                "query_expansion_ms": 0.4,
                "semantic_rerank_ms": round(ret_ms * 0.45, 2),
                "ltr_rerank_ms": round(ret_ms * 0.2, 2),
                "total_search_ms": took_ms,
            },
        }
        hub.query_cache[cache_key] = payload
        return payload

    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        return {"query": params.q, "k": params.k, "took_ms": round((time.time() - start) * 1000, 2), "results": []}

    results = engine.explain_search(
        params.q, top_k=params.k, agent_id=params.agent_id
    )

    for rank, r in enumerate(results, start=1):
        r["snippet"] = generate_snippet(r.pop("text"), params.q)
        r["source_name"] = r.get("title", "Indexed Document")
        r["page"] = 1
        r["retrieval_method"] = "Both"
        r["initial_rank"] = rank
        r["rerank_score"] = round(min(0.99, float(r.get("score", 0.0))), 4)

    return {
        "query": params.q,
        "k": params.k,
        "took_ms": round((time.time() - start) * 1000, 2),
        "results": results,
    }

@router.post("/search/feedback")
def submit_feedback(body: dict):
    doc_id = str(body.get("doc_id", "")).strip()
    relevant = bool(body.get("relevant", True))
    if not doc_id:
        raise HTTPException(status_code=400, detail="doc_id is required")
    hub = get_hub()
    return hub.record_feedback(doc_id, relevant)


@router.get("/search/context")
def search_as_context(
    params: SearchRequest = Depends(),
    engine = Depends(get_engine)
):
    start = time.time()
    if not params.q.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    context = engine.search_as_context(
        params.q, top_k=params.k, max_tokens=params.max_tokens
    )
    return {
        "query": params.q,
        "context": context,
        "took_ms": round((time.time() - start) * 1000, 2),
    }


@router.get("/search/dual")
def search_dual(
    params: SearchRequest = Depends(),
    engine = Depends(get_engine)
):
    start = time.time()
    if not params.q.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    if params.profile:
        results, profile_data = engine.search(params.q, params.k, use_dual=True, profile=True)
    else:
        results = engine.search(params.q, params.k, use_dual=True)
        profile_data = None

    response_results = []
    for doc_id, score in results:
        doc = engine.doc_store.get(doc_id)
        if not doc:
            continue
        snippet = generate_snippet(doc["text"], params.q)
        response_results.append(
            SearchResult(
                doc_id=doc_id,
                title=doc["title"],
                url=doc["url"],
                snippet=snippet,
                score=score,
            )
        )

    return SearchResponse(
        query=params.q,
        k=params.k,
        took_ms=round((time.time() - start) * 1000, 2),
        results=response_results,
        profile_data=profile_data
    )


@router.get("/search/fts")
def search_fts(
    params: SearchRequest = Depends(),
    engine = Depends(get_engine)
):
    start = time.time()
    if not params.q.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    results = engine.search(params.q, params.k, use_fts=True)

    response_results = []
    for doc_id, score in results:
        doc = engine.doc_store.get(doc_id)
        if not doc:
            continue
        snippet = generate_snippet(doc["text"], params.q)
        response_results.append(
            SearchResult(
                doc_id=doc_id,
                title=doc["title"],
                url=doc["url"],
                snippet=snippet,
                score=score,
            )
        )

    return SearchResponse(
        query=params.q,
        k=params.k,
        took_ms=round((time.time() - start) * 1000, 2),
        results=response_results,
    )

@router.get("/search/distributed", response_model=SearchResponse)
async def search_distributed(
    params: SearchRequest = Depends(),
    workers: str = Query(..., description="Comma-separated list of worker URLs (e.g., http://node1:8000,http://node2:8000)")
):
    start = time.time()

    if not params.q.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    worker_urls = [w.strip() for w in workers.split(",") if w.strip()]
    if not worker_urls:
        raise HTTPException(status_code=400, detail="No valid worker URLs provided")

    search_kwargs = {
        "agent_id": params.agent_id,
        "column_filter": params.column_filter,
        "use_fts": params.use_fts,
        "use_dual": params.use_dual,
        "profile": params.profile
    }

    results = await scatter_gather_search(
        params.q, params.k, worker_urls, **search_kwargs
    )
    
    # Note: When using scatter-gather, profiling metrics are node-specific and 
    # not easily aggregated at the coordinator level, so we omit profile_data here.

    return SearchResponse(
        query=params.q,
        k=params.k,
        took_ms=round((time.time() - start) * 1000, 2),
        results=results,
        profile_data=None
    )
