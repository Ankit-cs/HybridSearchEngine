"""
Local Offline Synthesizer
100% private, zero external API keys, zero cloud calls.
Supports token-by-token streaming with TTFT & tok/s telemetry
via local Ollama (http://localhost:11434) or deterministic extractive fallback.
"""
import json
import os
import re
import time
import urllib.request
from typing import Any, Dict, Generator, List, Tuple


class LLMClient:
    def __init__(self) -> None:
        self.mode = "local-offline"
        self.ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

    def _extractive_fallback(self, user_prompt: str) -> str:
        # Support both <source id="N"...>...</source> XML blocks and legacy [N] lines
        passages = re.findall(
            r'<source\s+id="(\d+)"[^>]*>(.*?)</source>',
            user_prompt,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if not passages:
            passages = re.findall(r"\[(\d+)\]\s*([^\n]+)", user_prompt)
        if not passages:
            return "No matching passages found in your uploaded documents."

        q_match = re.search(r"Question:\s*(.+)$", user_prompt, flags=re.IGNORECASE | re.DOTALL)
        q_tokens = set(re.findall(r"[a-z0-9]{3,}", (q_match.group(1) if q_match else "").lower()))

        sentences: List[str] = []
        for cit_id, raw_text in passages[:4]:
            cleaned = re.sub(r"\s+", " ", raw_text).strip()
            if ": " in cleaned and not cleaned.startswith("Title:") and not cleaned.startswith("Abstract"):
                cleaned = cleaned.split(": ", 1)[1].strip()
            # Pick the most query-relevant sentence (or first substantive sentence)
            cand_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if len(s.strip()) > 20]
            if not cand_sents:
                cand_sents = [cleaned[:240].strip()]
            best_sent = cand_sents[0]
            if q_tokens and len(cand_sents) > 1:
                best_sent = max(
                    cand_sents,
                    key=lambda s: len(q_tokens & set(re.findall(r"[a-z0-9]{3,}", s.lower()))),
                )
            best_sent = best_sent.rstrip(".")
            if best_sent:
                sentences.append(f"{best_sent} [{cit_id}].")

        return " ".join(sentences) if sentences else "Relevant evidence retrieved; inspect citations below."

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        try:
            payload = json.dumps({
                "model": self.ollama_model,
                "prompt": f"{system_prompt}\n\n{user_prompt}",
                "stream": False,
            }).encode("utf-8")
            req = urllib.request.Request(
                self.ollama_url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=0.15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                text = (data.get("response") or "").strip()
                if text:
                    return text
        except Exception:
            pass
        return self._extractive_fallback(user_prompt)

    def stream_generate(
        self, system_prompt: str, user_prompt: str
    ) -> Generator[Tuple[str, Dict[str, Any]], None, None]:
        """Yield (token_chunk, telemetry_dict) with TTFT and tokens/sec."""
        t0 = time.perf_counter()
        first_token_at: float | None = None
        token_count = 0

        try:
            payload = json.dumps({
                "model": self.ollama_model,
                "prompt": f"{system_prompt}\n\n{user_prompt}",
                "stream": True,
            }).encode("utf-8")
            req = urllib.request.Request(
                self.ollama_url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=0.2) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    tok = obj.get("response", "")
                    if tok:
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        token_count += 1
                        elapsed = max(0.001, time.perf_counter() - t0)
                        yield tok, {
                            "ttft_ms": round((first_token_at - t0) * 1000, 2),
                            "tokens_per_sec": round(token_count / elapsed, 1),
                            "total_tokens": token_count,
                            "engine": f"ollama:{self.ollama_model}",
                        }
                    if obj.get("done"):
                        return
        except Exception:
            pass

        # Instant offline extractive token stream
        text = self._extractive_fallback(user_prompt)
        words = text.split(" ")
        for idx, word in enumerate(words):
            chunk = word if idx == 0 else f" {word}"
            if first_token_at is None:
                first_token_at = time.perf_counter()
            token_count += 1
            elapsed = max(0.0005, time.perf_counter() - t0)
            yield chunk, {
                "ttft_ms": round((first_token_at - t0) * 1000, 2),
                "tokens_per_sec": round(token_count / elapsed, 1),
                "total_tokens": token_count,
                "engine": "local-extractive",
            }
