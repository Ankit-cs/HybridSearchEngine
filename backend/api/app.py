from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, Request
from contextlib import asynccontextmanager
from dotenv import load_dotenv
import os
import time
import uuid

load_dotenv()

from api.routes.search import router as search_router
from api.routes.agentic import router as agentic_router
from api.routes.graph import router as graph_router
from api.routes.generate import router as generate_router
from api.routes.documents import router as documents_router
from api.routes.eval import router as eval_router
from api.routes.health import router as health_router
from api.routes.lab import router as lab_router
from api.routes.threads import router as threads_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Purely private, offline Knowledge Hub mode: pre-warm FAISS & NLLB translator in background
    from api.routes.documents import get_hub
    from api.routes.search import warm_translation_async
    app.state.engine = None
    get_hub().warm_faiss_async()
    warm_translation_async()
    yield
    print("Shutting down Docudex Private Offline API")


app = FastAPI(
    title="Docudex Private Offline API",
    version="2.0",
    description="100% Offline, Private Organization AI Research & Knowledge Discovery Platform",
    lifespan=lifespan,
)

allowed_origins = os.getenv("ALLOWED_ORIGINS", "*").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    start_time = time.perf_counter()
    response = await call_next(request)
    process_time = (time.perf_counter() - start_time) * 1000
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Backend-Latency-MS"] = f"{process_time:.2f}"
    return response


app.include_router(search_router)
app.include_router(agentic_router)
app.include_router(graph_router)
app.include_router(generate_router)
app.include_router(documents_router)
app.include_router(eval_router)
app.include_router(health_router)
app.include_router(lab_router)
app.include_router(threads_router)


@app.get("/health")
def health():
    return {"status": "ok", "version": "2.0", "mode": "private-offline"}
