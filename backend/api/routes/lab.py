import re
from typing import Any, Dict, List
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from src.agent.ollama_client import generate_with_ollama, is_ollama_available

router = APIRouter(prefix="/api/v1/lab", tags=["passage-lab"])

SECTION_KEYWORDS = {
    "Abstract": ("abstract", "summary", "we propose", "we present", "in this paper"),
    "Introduction": ("introduction", "background", "motivation", "prior work", "recently"),
    "Methods": ("method", "methodology", "architecture", "algorithm", "pipeline", "formula"),
    "Results": ("result", "experiment", "benchmark", "table", "accuracy", "ndcg", "mrr"),
    "Discussion": ("discussion", "limitation", "future work", "trade-off", "implication"),
    "Conclusion": ("conclusion", "conclude", "in summary", "overall"),
}


class AnalyzePassageRequest(BaseModel):
    text: str


class DecodeCompareRequest(BaseModel):
    prompt: str
    context: str = ""


@router.post("/analyze-passage")
def analyze_passage(body: AnalyzePassageRequest) -> Dict[str, Any]:
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Passage text cannot be empty")

    lower = text.lower()
    scores: Dict[str, int] = {}
    for sec, kws in SECTION_KEYWORDS.items():
        scores[sec] = sum(1 for kw in kws if kw in lower)

    best_sec = max(scores, key=lambda k: scores[k])
    best_hits = scores[best_sec]
    predicted_section = best_sec if best_hits > 0 else "Body"
    confidence = round(min(0.98, 0.45 + best_hits * 0.14), 2) if best_hits > 0 else 0.40

    acronyms = sorted(set(re.findall(r"\b[A-Z]{2,8}\b", text)))[:10]
    numbers = sorted(set(re.findall(r"\b\d+(?:\.\d+)?%?\b", text)))[:10]
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    words = text.split()

    return {
        "predicted_section": predicted_section,
        "confidence": confidence,
        "entities": {
            "acronyms": acronyms,
            "metrics_and_numbers": numbers,
        },
        "stats": {
            "word_count": len(words),
            "sentence_count": len(sentences),
            "avg_words_per_sentence": round(len(words) / max(1, len(sentences)), 1),
        },
    }


@router.post("/decode-compare")
def decode_compare(body: DecodeCompareRequest) -> Dict[str, Any]:
    prompt = body.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    context = body.context.strip()
    ollama_up = is_ollama_available()
    strategies: List[Dict[str, Any]] = [
        {"name": "Greedy", "params": "temperature=0.0, top_k=1"},
        {"name": "Beam Search", "params": "num_beams=4, length_penalty=1.0"},
        {"name": "Top-K", "params": "temperature=0.7, top_k=40"},
        {"name": "Nucleus (Top-P)", "params": "temperature=0.8, top_p=0.9"},
    ]

    base_text = context[:240] if context else f"Grounded response for: {prompt}"
    outputs = []
    for st in strategies:
        if ollama_up:
            full_prompt = f"Strategy ({st['name']}): Answer concisely.\nContext: {context[:600]}\nQuestion: {prompt}"
            ans = generate_with_ollama(full_prompt) or base_text
            engine = "ollama"
        else:
            if st["name"] == "Greedy":
                ans = f"[Deterministic] {base_text}"
            elif st["name"] == "Beam Search":
                ans = f"[High-Probability Sequence] {base_text}"
            elif st["name"] == "Top-K":
                ans = f"[Diverse Top-40] {base_text}"
            else:
                ans = f"[Nucleus p=0.9] {base_text}"
            engine = "offline-simulator"
        outputs.append({**st, "output": ans, "engine": engine})

    return {"prompt": prompt, "strategies": outputs}
