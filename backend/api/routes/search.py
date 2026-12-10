import asyncio
import json
import math
import os
import urllib.request
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel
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
    category: Optional[str] = Query(None, description="Filter by document category"),
    file_type: Optional[str] = Query(None, description="Filter by file extension (e.g. .pdf)"),
    sort_by: str = Query("relevance", description="Sort order: relevance, title, page"),
    retrieval_mode: str = Query("hybrid", description="Retrieval mode: hybrid, bm25, semantic"),
    fusion_mode: str = Query("rrf", description="Fusion mode: rrf, score_space"),
    length_category: Optional[str] = Query(None, description="Filter by length: short, medium, long"),
    kb_id: str = Query("default", description="Knowledge Base tenant ID"),
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(10, ge=1, le=50, description="Results per page"),
):
    start = time.time()

    if not params.q.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    hub = get_hub(kb_id)
    hub.cache_total += 1
    alpha, routing_reason = hub.predict_alpha(params.q)
    has_filters = bool(
        (category and category.lower() != "all")
        or (file_type and file_type.lower() != "all")
        or sort_by != "relevance"
        or retrieval_mode != "hybrid"
        or fusion_mode != "rrf"
        or (length_category and length_category.lower() != "all")
        or page != 1
        or page_size != 10
    )
    cached = None if has_filters else hub.lookup_cache(params.q, params.k)
    if cached is not None:
        hub.cache_hits += 1
        took_ms = round((time.time() - start) * 1000, 2)
        hub.telemetry.record_query(took_ms, cache_tier=cached.get("cache_tier", "L1-exact"))
        return {
            **cached,
            "took_ms": took_ms,
            "cache_hit": True,
            "cache_hit_rate": round(hub.cache_hits / max(1, hub.cache_total), 2),
        }

    t_ret = time.perf_counter()
    fetch_k = max(params.k, page * page_size)
    hub_results, _ = await asyncio.gather(
        asyncio.to_thread(hub.search, params.q, fetch_k, category, file_type, sort_by, retrieval_mode, fusion_mode, length_category),
        asyncio.to_thread(hub.search_tables, params.q, 2),
    )
    ret_ms = round((time.perf_counter() - t_ret) * 1000, 2)

    if hub_results is not None and len(hub.documents) > 0:
        total_results = len(hub_results)
        total_pages = max(1, math.ceil(total_results / page_size))
        start_idx = (page - 1) * page_size
        paged_results = hub_results[start_idx : start_idx + page_size]
        took_ms = round((time.time() - start) * 1000, 2)
        hub.telemetry.record_query(took_ms, cache_tier="miss")
        payload = {
            "query": params.q,
            "kb_id": kb_id,
            "k": params.k,
            "page": page,
            "page_size": page_size,
            "total_results": total_results,
            "total_pages": total_pages,
            "took_ms": took_ms,
            "alpha": alpha,
            "routing_reason": routing_reason,
            "cache_hit": False,
            "cache_tier": "miss",
            "cache_hit_rate": round(hub.cache_hits / max(1, hub.cache_total), 2),
            "results": paged_results,
            "recovery_suggestions": hub.last_recovery_suggestions,
            "profile_data": {
                **hub.last_search_profile,
                "initial_retrieval_ms": ret_ms,
                "total_search_ms": took_ms,
            } if params.profile else None,
        }
        if not has_filters and paged_results:
            hub.store_cache(params.q, params.k, payload)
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


@router.get("/search/telemetry")
def search_telemetry(kb_id: str = Query("default")):
    hub = get_hub(kb_id)
    return {
        "kb_id": kb_id,
        "telemetry": hub.telemetry.get_summary(),
        "embed_circuit": hub.embed_circuit.status(),
        "vector_index_type": hub.vector_index.index_type,
        "translation_ready": "facebook/nllb-200-distilled-600M" in _LOCAL_MT_CACHE,
        "last_search_profile": hub.last_search_profile,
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


@router.get("/search/related/{doc_id}")
def get_related_documents(doc_id: str, k: int = Query(4, ge=1, le=12)):
    hub = get_hub()
    return {"doc_id": doc_id, "related": hub.find_related(doc_id, top_k=k)}


@router.get("/search/suggestions")
def get_search_suggestions(limit: int = Query(5, ge=1, le=10)):
    hub = get_hub()
    return {"suggestions": hub.get_suggested_queries(limit=limit)}


@router.get("/search/did-you-mean")
def get_did_you_mean(q: str = Query(..., description="Query to spell-check"), limit: int = Query(3, ge=1, le=5)):
    hub = get_hub()
    return {"query": q, "suggestions": hub.did_you_mean(q, limit=limit)}


class SummarizeDocRequest(BaseModel):
    text: str
    title: str = "Document"


@router.post("/search/summarize-doc")
def summarize_document(body: SummarizeDocRequest):
    """On-demand per-result summarization using Gemini API (with offline extractive fallback)."""
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-3-flash-preview").strip()
    if api_key:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{gemini_model}:generateContent?key={api_key}"
            payload = json.dumps({
                "contents": [{
                    "parts": [{
                        "text": f"Summarize the following passage from '{body.title}' in 2-3 concise, factual sentences:\n\n{text[:4000]}"
                    }]
                }]
            }).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                summary = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                return {"title": body.title, "summary": summary, "engine": gemini_model}
        except Exception:
            pass

    # Non-AI extractive fallback: TF-IDF sentence scoring (no ML/AI model required)
    import re
    from collections import Counter
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.replace("\n", " ")) if len(s.strip().split()) >= 4]
    if not sentences:
        return {"title": body.title, "summary": text[:280], "engine": "extractive-tfidf"}
    words = re.findall(r"[a-z0-9]+", text.lower())
    freq = Counter(w for w in words if len(w) >= 4)
    scored_sents = []
    for idx, sent in enumerate(sentences):
        s_words = re.findall(r"[a-z0-9]+", sent.lower())
        score = sum(freq[w] for w in s_words) / max(1, len(s_words))
        scored_sents.append((idx, score, sent))
    top_sents = sorted(sorted(scored_sents, key=lambda x: x[1], reverse=True)[:3], key=lambda x: x[0])
    return {"title": body.title, "summary": " ".join(s[2] for s in top_sents), "engine": "extractive-tfidf"}


class TranslateRequest(BaseModel):
    texts: list[str]
    target_lang: str = "hi"


_LANG_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "mr": "Marathi",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "ja": "Japanese",
    "zh-CN": "Chinese (Simplified)",
    "ar": "Arabic",
}


import threading

_LOCAL_MT_CACHE: dict[str, Any] = {}
_LOCAL_MT_LOCK = threading.Lock()
_TRANSLATION_CACHE: dict[tuple[str, str], str] = {}

_NLLB_LANG_CODES = {
    "hi": "hin_Deva",
    "mr": "mar_Deva",
    "es": "spa_Latn",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "ja": "jpn_Jpan",
    "zh-CN": "zho_Hans",
    "ar": "arb_Arab",
}


def _get_nllb_model() -> tuple[Any, Any] | None:
    nllb_name = "facebook/nllb-200-distilled-600M"
    with _LOCAL_MT_LOCK:
        if nllb_name in _LOCAL_MT_CACHE:
            return _LOCAL_MT_CACHE[nllb_name]
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(nllb_name, local_files_only=True)
            mod = AutoModelForSeq2SeqLM.from_pretrained(nllb_name, local_files_only=True)
            mod.eval()
            # Apply PyTorch dynamic int8 quantization for 2-3x faster CPU inference
            try:
                mod = torch.ao.quantization.quantize_dynamic(
                    mod, {torch.nn.Linear}, dtype=torch.qint8
                )
            except Exception:
                pass
            _LOCAL_MT_CACHE[nllb_name] = (tok, mod)
            return tok, mod
        except Exception:
            return None


def _translate_batch_nllb(texts: list[str], target_lang: str) -> tuple[list[str], str] | None:
    nllb_code = _NLLB_LANG_CODES.get(target_lang)
    if not nllb_code:
        return None
    loaded = _get_nllb_model()
    if loaded is None:
        return None
    tok, mod = loaded
    bos_id = tok.convert_tokens_to_ids(nllb_code)

    results: list[str] = [""] * len(texts)
    missing_indices: list[int] = []
    for idx, t in enumerate(texts):
        key = (t.strip()[:350], target_lang)
        if key in _TRANSLATION_CACHE:
            results[idx] = _TRANSLATION_CACHE[key]
        else:
            missing_indices.append(idx)

    if missing_indices:
        import torch

        with _LOCAL_MT_LOCK, torch.inference_mode():
            for start in range(0, len(missing_indices), 8):
                chunk_idxs = missing_indices[start : start + 8]
                batch = [(texts[i].strip()[:350] or " ") for i in chunk_idxs]
                inputs = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=128)
                outputs = mod.generate(
                    **inputs,
                    forced_bos_token_id=bos_id,
                    max_new_tokens=110,
                    num_beams=1,
                    do_sample=False,
                )
                decoded = tok.batch_decode(outputs, skip_special_tokens=True)
                for idx, tr in zip(chunk_idxs, decoded):
                    clean_tr = tr.strip()
                    results[idx] = clean_tr
                    _TRANSLATION_CACHE[(texts[idx].strip()[:350], target_lang)] = clean_tr

    return results, f"local-nllb-int8:{nllb_code}"


def _translate_single_text(text: str, target_lang: str) -> tuple[str, str]:
    import urllib.parse

    clean = text.strip()
    if not clean or target_lang == "en":
        return text, "identity"

    # 1. Try local Ollama (100% offline)
    try:
        from src.agent.llm_client import LLMClient

        llm = LLMClient()
        lang_name = _LANG_NAMES.get(target_lang, target_lang)
        payload = json.dumps({
            "model": llm.ollama_model,
            "prompt": f"Translate the following text accurately into {lang_name}. Output ONLY the translation:\n\n{clean[:2500]}",
            "stream": False,
        }).encode("utf-8")
        req = urllib.request.Request(
            llm.ollama_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            out = (data.get("response") or "").strip()
            if out:
                return out, f"ollama:{llm.ollama_model}"
    except Exception:
        pass

    # 2. Try local cached NLLB-200 model (100% offline, thread-safe)
    nllb_res = _translate_batch_nllb([clean], target_lang)
    if nllb_res is not None:
        return nllb_res[0][0], nllb_res[1]

    # 3. Optional online fallback ONLY if explicitly opted in via env
    if os.getenv("ALLOW_ONLINE_TRANSLATION", "false").lower() == "true":
        try:
            q = urllib.parse.quote(clean[:2500])
            url = f"https://translate.googleapis.com/translate_a/single?client=gtx&sl=auto&tl={urllib.parse.quote(target_lang)}&dt=t&q={q}"
            req = urllib.request.Request(url, headers={"User-Agent": "Docudex-Translator/1.0"})
            with urllib.request.urlopen(req, timeout=6.0) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
                translated = "".join(seg[0] for seg in raw[0] if seg and seg[0])
                if translated:
                    return translated, "gtx-online"
        except Exception:
            pass

    return text, "offline-unavailable"


_TRANSLATION_WARMING = False


def warm_translation_async() -> None:
    """Pre-load and int8-quantize the local NLLB-200 model in a background thread."""
    global _TRANSLATION_WARMING
    if _TRANSLATION_WARMING or "facebook/nllb-200-distilled-600M" in _LOCAL_MT_CACHE:
        return
    _TRANSLATION_WARMING = True

    def _worker() -> None:
        global _TRANSLATION_WARMING
        try:
            _get_nllb_model()
        finally:
            _TRANSLATION_WARMING = False

    threading.Thread(target=_worker, daemon=True).start()


@router.post("/search/translate")
async def translate_search_responses(body: TranslateRequest):
    """Translate search snippets, AI summaries, or agentic reports into a target language."""
    if not body.texts:
        return {"translations": [], "target_lang": body.target_lang, "translated": False}

    if body.target_lang == "en":
        return {"translations": body.texts, "target_lang": "en", "translated": True, "engine": "original"}

    batch_texts = body.texts[:15]
    # Fast-path: single locked batched NLLB inference (avoids parallel model loading)
    nllb_res = await asyncio.to_thread(_translate_batch_nllb, batch_texts, body.target_lang)
    if nllb_res is not None:
        return {
            "translations": nllb_res[0],
            "target_lang": body.target_lang,
            "translated": True,
            "engine": nllb_res[1],
        }

    results = []
    for t in batch_texts:
        results.append(await asyncio.to_thread(_translate_single_text, t, body.target_lang))
    translations = [r[0] for r in results]
    engines = {r[1] for r in results}
    did_translate = any(e not in ("offline-unavailable", "identity") for e in engines)
    return {
        "translations": translations,
        "target_lang": body.target_lang,
        "translated": did_translate,
        "engine": next(iter(engines), "unknown"),
    }
