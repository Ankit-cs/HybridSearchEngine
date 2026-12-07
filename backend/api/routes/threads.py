import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from src.utils.config import DATA_DIR

router = APIRouter(prefix="/api/v1/threads", tags=["threads"])

THREADS_PATH = DATA_DIR / "threads.json"


def _load_threads() -> List[Dict[str, Any]]:
    if not THREADS_PATH.exists():
        return []
    try:
        return json.loads(THREADS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save_threads(threads: List[Dict[str, Any]]) -> None:
    THREADS_PATH.parent.mkdir(parents=True, exist_ok=True)
    THREADS_PATH.write_text(json.dumps(threads, indent=2), encoding="utf-8")


class ThreadMessage(BaseModel):
    role: str
    content: str
    citations: Optional[List[Dict[str, Any]]] = None


class CreateThreadRequest(BaseModel):
    title: str
    messages: List[ThreadMessage] = []


@router.get("")
def list_threads():
    threads = _load_threads()
    return {"threads": threads}


@router.post("")
def save_thread(body: CreateThreadRequest):
    threads = _load_threads()
    thread_id = uuid.uuid4().hex[:12]
    entry = {
        "thread_id": thread_id,
        "title": body.title.strip() or "Untitled Research",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "messages": [m.model_dump() for m in body.messages],
    }
    threads.insert(0, entry)
    _save_threads(threads[:50])
    return entry


@router.get("/{thread_id}")
def get_thread(thread_id: str):
    for t in _load_threads():
        if t["thread_id"] == thread_id:
            return t
    raise HTTPException(status_code=404, detail="Thread not found")


@router.delete("/{thread_id}")
def delete_thread(thread_id: str):
    threads = _load_threads()
    remaining = [t for t in threads if t["thread_id"] != thread_id]
    if len(remaining) == len(threads):
        raise HTTPException(status_code=404, detail="Thread not found")
    _save_threads(remaining)
    return {"deleted": thread_id}
