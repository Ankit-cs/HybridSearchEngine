"""
Local Offline Synthesizer
100% private, zero external API keys, zero cloud calls.
Uses local Ollama (http://localhost:11434) when available,
and falls back to deterministic extractive synthesis.
"""
import json
import os
import re
import urllib.request
from typing import List


class LLMClient:
    def __init__(self) -> None:
        self.mode = "local-offline"
        self.ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        # 1. Try local Ollama if running on localhost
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

        # 2. Deterministic offline extractive fallback
        passages = re.findall(r"\[(\d+)\]\s*([^\n]+)", user_prompt)
        if not passages:
            return "No matching passages found in your uploaded documents."

        sentences: List[str] = []
        for cit_id, text in passages[:3]:
            cleaned = text.strip()
            if ": " in cleaned:
                cleaned = cleaned.split(": ", 1)[1].strip()
            first_sentence = cleaned.split(".")[0].strip()
            if first_sentence:
                sentences.append(f"{first_sentence} [{cit_id}].")

        return " ".join(sentences) if sentences else "Relevant evidence retrieved; inspect citations below."
