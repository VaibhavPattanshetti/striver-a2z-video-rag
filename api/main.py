"""FastAPI backend for Striver's A2Z DSA Sheet Video RAG."""

import json
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from groq import APIStatusError, RateLimitError
from pydantic import BaseModel, Field

from striver_rag import config
from striver_rag.answer import answer as answer_question
from striver_rag.answer import search_only
from striver_rag.index import collection_name, ensure_collection
from striver_rag.index import stats as index_stats
from striver_rag.topics import TOPICS, classify_topic

STATIC_DIR = Path(__file__).resolve().parent / "static"
_META_CACHE: dict | None = None


def _compute_meta() -> dict:
    ids = sorted(p.stem for p in config.TRANSCRIPT_DIR.glob("*.json"))
    if not ids and config.BUNDLE_META_PATH.exists():
        return json.loads(config.BUNDLE_META_PATH.read_text(encoding="utf-8"))

    from striver_rag.transcribe import load_transcript

    seconds = 0.0
    counts = {t: 0 for t in TOPICS}
    for vid in ids:
        data = load_transcript(vid)
        if data:
            topic = classify_topic(data.get("title", ""), vid)
            counts[topic] = counts.get(topic, 0) + 1
            if data.get("duration"):
                seconds += float(data["duration"])
            elif data.get("segments"):
                seconds += float(data["segments"][-1]["end"])
    topics = [{"name": t, "lectures": counts[t]} for t in TOPICS if counts[t] > 0]
    return {"lectures": len(ids), "hours": round(seconds / 3600, 1), "topics": topics}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-load the embedding model, Qdrant bundle (if any), and metadata before serving."""
    global _META_CACHE
    from striver_rag.embed import get_embedder

    print("Loading embedding model...", flush=True)
    embedder = get_embedder()
    ensure_collection()
    _META_CACHE = _compute_meta()
    print(
        f"Ready: {embedder.name} ({embedder.dim}-dim) | "
        f"{_META_CACHE['lectures']} lectures ({_META_CACHE['hours']}h)",
        flush=True,
    )
    yield


app = FastAPI(title="Striver A2Z DSA Video RAG", version="0.1.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=config.MAX_QUESTION_CHARS)
    top_k: int = Field(default=config.TOP_K, ge=1, le=20)
    topic: str | None = Field(default=None, max_length=64)


_HITS: dict[str, deque] = defaultdict(deque)


def _rate_limit(request: Request) -> None:
    client = request.client.host if request.client else "unknown"
    now = time.monotonic()
    window = _HITS[client]

    while window and now - window[0] > config.RATE_LIMIT_WINDOW_SECONDS:
        window.popleft()

    if len(window) >= config.RATE_LIMIT_REQUESTS:
        raise HTTPException(
            status_code=429,
            detail=f"Slow down — max {config.RATE_LIMIT_REQUESTS} AI summaries per "
            f"{config.RATE_LIMIT_WINDOW_SECONDS}s.",
        )
    window.append(now)


@app.get("/health")
def health():
    model = config.LLM_MODEL or (
        config.GEMINI_MODEL if config.LLM_BACKEND == "gemini" else config.GROQ_MODEL
    )
    return {
        "status": "ok",
        "llm_backend": config.LLM_BACKEND,
        "llm_model": model,
        "embed_model": config.EMBED_MODEL,
        "collection": collection_name(),
    }


@app.get("/stats")
def stats():
    info = index_stats()
    info.pop("videos", None)
    return info


@app.get("/meta")
def meta():
    global _META_CACHE
    if _META_CACHE is None:
        _META_CACHE = _compute_meta()
    return _META_CACHE


@app.post("/search")
def search(payload: AskRequest):
    """Instant timestamp search — no LLM, free, unlimited."""
    return search_only(payload.question, top_k=payload.top_k, topic=payload.topic)


@app.post("/ask")
def ask(payload: AskRequest, request: Request):
    """Optional grounded AI summary with rate limiting and error handling."""
    _rate_limit(request)
    try:
        return answer_question(payload.question, top_k=payload.top_k, topic=payload.topic)
    except RateLimitError:
        raise HTTPException(
            status_code=429,
            detail="The LLM provider's rate limit was reached. Try again in a moment — "
            "timestamp search above still works without limits.",
        )
    except APIStatusError as exc:
        raise HTTPException(status_code=502, detail=f"LLM provider error: {exc.status_code}")
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
