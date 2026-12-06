"""
Local Offline Synthesizer
100% private, zero external API keys, zero network calls.
All document data stays strictly on-premise.
"""
import re
from typing import List


class LLMClient:
    def __init__(self) -> None:
        self.mode = "local-offline"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """
        Deterministically synthesize a concise, grounded answer from the
        numbered context passages in user_prompt without calling any external API.
        """
        del system_prompt
        passages = re.findall(r"\[(\d+)\]\s*([^\n]+)", user_prompt)
        if not passages:
            return "No matching passages found in your uploaded documents."

        sentences: List[str] = []
        for cit_id, text in passages[:3]:
            cleaned = text.strip()
            # Strip leading "Source (Page X): " prefix if present
            if ": " in cleaned:
                cleaned = cleaned.split(": ", 1)[1].strip()
            first_sentence = cleaned.split(".")[0].strip()
            if first_sentence:
                sentences.append(f"{first_sentence} [{cit_id}].")

        return " ".join(sentences) if sentences else "Relevant evidence retrieved; inspect citations below."
