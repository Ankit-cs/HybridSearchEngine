"""Optional local Ollama LLM client and query-quality guardrail."""

import json
import os
from typing import Any, Dict, Generator, Optional
import urllib.request

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")


def is_ollama_available(base_url: str = OLLAMA_BASE_URL, timeout: float = 1.5) -> bool:
    """Return True if a local Ollama server responds on /api/tags."""
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def generate_with_ollama(
    prompt: str,
    model: str = OLLAMA_MODEL,
    base_url: str = OLLAMA_BASE_URL,
    timeout: float = 30.0,
) -> Optional[str]:
    """Generate a complete response from local Ollama, or None if unavailable."""
    payload = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("response")
    except Exception:
        return None


def stream_with_ollama(
    prompt: str,
    model: str = OLLAMA_MODEL,
    base_url: str = OLLAMA_BASE_URL,
    timeout: float = 60.0,
) -> Generator[str, None, None]:
    """Yield response tokens from local Ollama."""
    payload = json.dumps({"model": model, "prompt": prompt, "stream": True}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            if not raw_line:
                continue
            chunk = json.loads(raw_line.decode("utf-8"))
            token = chunk.get("response", "")
            if token:
                yield token
            if chunk.get("done"):
                break


def check_query_quality(query: str) -> Dict[str, Any]:
    """Lightweight pre-retrieval guardrail for vague or malformed queries."""
    cleaned = " ".join(query.strip().split())
    if len(cleaned) < 3:
        return {
            "ok": False,
            "reason": "Query is too short.",
            "suggestion": "Enter at least 3 characters or a specific topic.",
        }
    words = cleaned.split()
    if len(words) == 1 and len(words[0]) < 4:
        return {
            "ok": False,
            "reason": "Single short token may be ambiguous.",
            "suggestion": f"Try expanding '{cleaned}' with more context.",
        }
    return {"ok": True, "reason": "ok", "suggestion": None}
