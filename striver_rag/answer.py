"""Retrieve -> grounded LLM summary + verified timestamp citations."""

import re

from groq import Groq

from striver_rag.config import (
    CONFIDENT_DISTANCE,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GROQ_API_KEY,
    GROQ_MODEL,
    LLM_BACKEND,
    LLM_MODEL,
    MAX_DISTANCE,
    REFUSAL,
    TOP_K,
)
from striver_rag.index import search, title_overlap
from striver_rag.models import Chunk

_GROQ_CLIENT: Groq | None = None

SYSTEM_PROMPT = f"""You are answering using ONLY the transcript excerpts below, which come from
Striver's A2Z DSA Course lectures. The transcripts are auto-generated and may
contain minor spelling quirks — read past obvious speech-to-text errors on DSA terms.

Rules:
- Answer ONLY from the excerpts. If they don't cover the question, say exactly:
  "{REFUSAL}"
- Cite inline with [1], [2], etc. using the excerpt numbers given below.
- Answer clearly in English (4-6 sentences max).
- Never invent a timestamp or a lecture name."""

_CITATION_RE = re.compile(r"\[(\d+)\]")


def get_groq_client() -> Groq:
    global _GROQ_CLIENT
    if _GROQ_CLIENT is None:
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not set in .env.")
        _GROQ_CLIENT = Groq(api_key=GROQ_API_KEY)
    return _GROQ_CLIENT


def _call_gemini(system: str, user: str) -> str:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set in .env.")
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.generate_content(
        model=LLM_MODEL or GEMINI_MODEL,
        contents=user,
        config=types.GenerateContentConfig(system_instruction=system, temperature=0.2),
    )
    return (response.text or "").strip()


def _call_groq(system: str, user: str) -> str:
    response = get_groq_client().chat.completions.create(
        model=LLM_MODEL or GROQ_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.2,
    )
    return (response.choices[0].message.content or "").strip()


def _chat(system: str, user: str) -> str:
    """Route to the configured LLM backend (gemini | groq)."""
    backend = LLM_BACKEND.lower()
    if backend == "none":
        raise RuntimeError("LLM summaries are disabled (no API key set or STRIVER_LLM_BACKEND=none).")
    if backend == "gemini":
        return _call_gemini(system, user)
    if backend == "groq":
        return _call_groq(system, user)
    raise RuntimeError(f"Unknown STRIVER_LLM_BACKEND={LLM_BACKEND!r}. Use 'gemini', 'groq', or 'none'.")


def build_context(chunks: list[Chunk]) -> str:
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        blocks.append(f'[{i}] "{chunk.video_title}" @ {chunk.timestamp}\n{chunk.text}')
    return "\n\n".join(blocks)


def _citation(chunk: Chunk, distance: float) -> dict:
    return {
        "title": chunk.video_title,
        "topic": chunk.topic,
        "timestamp": chunk.timestamp,
        "url": chunk.url,
        "start_sec": chunk.link_sec,
        "video_id": chunk.video_id,
        "distance": round(distance, 4),
    }


def _renumber(text: str, hits: list[tuple[Chunk, float]]) -> tuple[str, list[dict]]:
    """Keep only citations the LLM actually used and renumber them 1..N."""
    order: list[int] = []
    for match in _CITATION_RE.finditer(text):
        idx = int(match.group(1))
        if 1 <= idx <= len(hits) and idx not in order:
            order.append(idx)

    if not order:
        return text, []

    remap = {old: new for new, old in enumerate(order, start=1)}
    rewritten = _CITATION_RE.sub(
        lambda m: f"[{remap[int(m.group(1))]}]" if int(m.group(1)) in remap else "",
        text,
    )
    citations = [_citation(*hits[old - 1]) for old in order]
    return rewritten, citations


def answer(
    question: str,
    top_k: int = TOP_K,
    video_id: str | None = None,
    topic: str | None = None,
    max_distance: float | None = None,
) -> dict:
    """Return {'answer', 'citations', 'grounded', 'retrieved'} with 3 safety guards."""
    question = question.strip()
    if not question:
        return {"answer": REFUSAL, "citations": [], "grounded": False, "retrieved": 0}

    hits = search(question, top_k=top_k, video_id=video_id, topic=topic, max_distance=max_distance)

    # Guard 1: Nothing passed MAX_DISTANCE -> refuse immediately without calling LLM.
    if not hits:
        return {"answer": REFUSAL, "citations": [], "grounded": False, "retrieved": 0}

    chunks = [chunk for chunk, _ in hits]
    user_prompt = f"EXCERPTS\n{build_context(chunks)}\n\nQUESTION: {question}"
    text = _chat(SYSTEM_PROMPT, user_prompt)

    # Guard 2: Model read the excerpts and decided they don't cover the question.
    if REFUSAL.lower() in text.lower():
        return {"answer": REFUSAL, "citations": [], "grounded": False, "retrieved": len(hits)}

    text, citations = _renumber(text, hits)

    # Guard 3: Answer with zero inline citations is not grounded in the video.
    return {
        "answer": text,
        "citations": citations,
        "grounded": bool(citations),
        "retrieved": len(hits),
    }


def retrieve_only(question: str, top_k: int = TOP_K, filtered: bool = False) -> list[tuple[Chunk, float]]:
    """Raw retrieval helper used by evaluation and CLI search."""
    return search(question, top_k=top_k, max_distance=None if filtered else 2.0)


def _is_confident(question: str, hits: list[tuple[Chunk, float]]) -> bool:
    if not hits:
        return False
    chunk, distance = hits[0]
    return title_overlap(question, chunk.video_title) > 0 or distance <= CONFIDENT_DISTANCE


def search_only(
    question: str,
    top_k: int = TOP_K,
    video_id: str | None = None,
    topic: str | None = None,
) -> dict:
    """Instant timestamp search without calling any LLM."""
    question = question.strip()
    if not question:
        return {"results": [], "confident": False, "query": question}

    hits = search(question, top_k=top_k, video_id=video_id, topic=topic)
    return {
        "query": question,
        "confident": _is_confident(question, hits),
        "results": [
            {
                "title": chunk.video_title,
                "topic": chunk.topic,
                "timestamp": chunk.timestamp,
                "url": chunk.url,
                "start_sec": chunk.link_sec,
                "end_sec": chunk.end_sec,
                "video_id": chunk.video_id,
                "distance": round(distance, 4),
                "preview": chunk.text.split("\n\n", 1)[-1][:240].strip(),
            }
            for chunk, distance in hits
        ],
    }
