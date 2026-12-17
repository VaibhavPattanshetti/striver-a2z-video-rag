"""Qdrant vector store operations: upsert, search + title re-rank, and .npz export/import."""

import atexit
import json
import re
import uuid
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from striver_rag.config import (
    BUNDLE_VECTORS_PATH,
    COLLECTION,
    MAX_DISTANCE,
    QDRANT_API_KEY,
    QDRANT_PATH,
    QDRANT_URL,
    TITLE_BOOST,
    TOP_K,
    UPSERT_BATCH,
    USE_BUNDLE,
)
from striver_rag.embed import get_embedder
from striver_rag.models import Chunk, _NAMESPACE
from striver_rag.topics import classify_topic
from striver_rag.util import with_retry

_CLIENT: QdrantClient | None = None


def _close_client() -> None:
    """Cleanly close Qdrant before Python exits so shutdown prints no noise."""
    global _CLIENT
    if _CLIENT is not None:
        try:
            _CLIENT.close()
        except Exception:
            pass
        _CLIENT = None


atexit.register(_close_client)


def _use_bundle() -> bool:
    if QDRANT_URL:
        return False
    mode = USE_BUNDLE.lower()
    if mode in ("1", "true", "yes"):
        return BUNDLE_VECTORS_PATH.exists()
    if mode in ("0", "false", "no"):
        return False
    return BUNDLE_VECTORS_PATH.exists() and not (QDRANT_PATH / "meta.json").exists()


def _load_bundle_client(client: QdrantClient, name: str) -> None:
    import numpy as np

    data = np.load(BUNDLE_VECTORS_PATH, allow_pickle=False)
    model = str(data["model"])
    if model != get_embedder().name:
        raise RuntimeError(
            f"Bundle vectors were built with {model}, but STRIVER_EMBED_MODEL is {get_embedder().name}."
        )
    vectors = data["vectors"].astype("float32")
    payloads = json.loads(str(data["payloads"]))
    dim = int(data["dim"])

    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )

    batch_size = 512
    for start in range(0, len(vectors), batch_size):
        chunk_payloads = payloads[start : start + batch_size]
        points = [
            PointStruct(
                id=str(uuid.uuid5(_NAMESPACE, p["chunk_id"])),
                vector=v.tolist(),
                payload=p,
            )
            for v, p in zip(vectors[start : start + batch_size], chunk_payloads)
        ]
        client.upsert(collection_name=name, points=points, wait=True)


def get_client() -> QdrantClient:
    """Connect to Qdrant Cloud, bundled in-memory .npz, or local disk storage."""
    global _CLIENT
    if _CLIENT is None:
        if QDRANT_URL:
            _CLIENT = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY or None)
        elif _use_bundle():
            _CLIENT = QdrantClient(":memory:")
        else:
            QDRANT_PATH.mkdir(parents=True, exist_ok=True)
            try:
                _CLIENT = QdrantClient(path=str(QDRANT_PATH))
            except RuntimeError as exc:
                if "already accessed" in str(exc) or "Storage folder" in str(exc):
                    raise RuntimeError(
                        "The local Qdrant folder is already open in another process "
                        "(for example, the web server is running). Stop it first or set QDRANT_URL."
                    ) from exc
                raise
    return _CLIENT


def collection_name() -> str:
    """Include vector dim in the name (e.g. striver_dsa_384) to avoid size mismatches."""
    return f"{COLLECTION}_{get_embedder().dim}"


def ensure_collection() -> str:
    client = get_client()
    name = collection_name()

    if not client.collection_exists(name):
        if _use_bundle():
            _load_bundle_client(client, name)
            return name
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(
                size=get_embedder().dim,
                distance=Distance.COSINE,
            ),
        )
        if QDRANT_URL:
            client.create_payload_index(
                collection_name=name,
                field_name="video_id",
                field_schema=PayloadSchemaType.KEYWORD,
            )
            client.create_payload_index(
                collection_name=name,
                field_name="topic",
                field_schema=PayloadSchemaType.KEYWORD,
            )
    return name


def upsert_chunks(chunks: list[Chunk], batch_size: int = UPSERT_BATCH) -> int:
    """Embed and upsert chunks. Safe to re-run: deterministic UUID overwrites cleanly."""
    if not chunks:
        return 0

    name = ensure_collection()
    client = get_client()
    embedder = get_embedder()

    total = 0
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = embedder.embed_documents([c.text for c in batch])
        points = [
            PointStruct(id=c.point_id, vector=v, payload=c.to_payload())
            for c, v in zip(batch, vectors)
        ]
        with_retry(
            lambda: client.upsert(collection_name=name, points=points, wait=True),
            label=f"upsert {len(points)} points",
        )
        total += len(points)

    return total


def delete_video(video_id: str) -> None:
    client = get_client()
    name = ensure_collection()
    client.delete(
        collection_name=name,
        points_selector=Filter(
            must=[FieldCondition(key="video_id", match=MatchValue(value=video_id))]
        ),
        wait=True,
    )


def indexed_video_ids() -> set[str]:
    client = get_client()
    name = collection_name()
    if not client.collection_exists(name):
        return set()

    found: set[str] = set()
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=name,
            limit=1000,
            offset=offset,
            with_payload=["video_id"],
            with_vectors=False,
        )
        for point in points:
            if point.payload and point.payload.get("video_id"):
                found.add(point.payload["video_id"])
        if offset is None:
            break
    return found


_STOP = {
    "kaise", "kya", "hai", "hain", "me", "ka", "ki", "ke", "aur", "kab", "karte",
    "karna", "hota", "nikale", "solve", "kare", "chahiye", "use", "kahan", "se",
    "ko", "pehchane", "difference", "farak", "the", "a", "an", "is", "are", "in",
    "what", "why", "how", "do", "does", "to", "of", "for", "and", "or", "with",
    "video", "dsa", "course", "striver", "strivers", "a2z", "sheet", "lecture",
    "leetcode", "interview", "questions", "question", "explained", "shot",
    "problem", "problems", "approach", "approaches", "optimal", "brute", "better",
    "solution", "code", "codes", "part", "hard", "medium", "easy", "introduction",
}


def _stem(word: str) -> str:
    for suffix in ("es", "s"):
        if len(word) > 4 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def _terms(text: str) -> set[str]:
    return {
        _stem(w)
        for w in re.findall(r"[a-z0-9]+", text.lower())
        if w not in _STOP and (w.isdigit() or len(w) > 2)
    }


def title_overlap(query: str, title: str) -> int:
    """Count meaningful query words that appear in the lecture title."""
    return len(_terms(query) & _terms(title))


def search(
    query: str,
    top_k: int = TOP_K,
    video_id: str | None = None,
    topic: str | None = None,
    max_distance: float | None = None,
) -> list[tuple[Chunk, float]]:
    """Return [(chunk, distance)] sorted best-first by cosine distance + title boost."""
    name = ensure_collection()
    client = get_client()
    vector = get_embedder().embed_query(query)

    conditions = []
    if video_id:
        conditions.append(FieldCondition(key="video_id", match=MatchValue(value=video_id)))
    if topic and topic.lower() != "all":
        conditions.append(FieldCondition(key="topic", match=MatchValue(value=topic)))
    query_filter = Filter(must=conditions) if conditions else None

    cutoff = MAX_DISTANCE if max_distance is None else max_distance

    results = client.query_points(
        collection_name=name,
        query=vector,
        limit=max(top_k * 4, 20),
        with_payload=True,
        query_filter=query_filter,
    ).points

    scored: list[tuple[float, float, Chunk]] = []
    for point in results:
        distance = 1.0 - float(point.score)
        if distance > cutoff:
            continue
        chunk = Chunk.from_payload(point.payload)
        overlap = title_overlap(query, chunk.video_title)
        scored.append((distance - TITLE_BOOST * overlap, distance, chunk))

    scored.sort(key=lambda row: row[0])
    return [(chunk, distance) for _, distance, chunk in scored[:top_k]]


def tag_topics() -> dict:
    """Write canonical 'topic' payload onto every existing chunk in the active collection."""
    client = get_client()
    name = ensure_collection()

    vid_titles: dict[str, str] = {}
    total_chunks = 0
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=name,
            limit=512,
            offset=offset,
            with_payload=["video_id", "video_title"],
            with_vectors=False,
        )
        for p in points:
            total_chunks += 1
            pl = p.payload or {}
            vid = pl.get("video_id")
            if vid and vid not in vid_titles:
                vid_titles[vid] = pl.get("video_title", "")
        if offset is None:
            break

    topic_videos: dict[str, int] = {}
    for vid, title in vid_titles.items():
        topic = classify_topic(title, vid)
        topic_videos[topic] = topic_videos.get(topic, 0) + 1
        client.set_payload(
            collection_name=name,
            payload={"topic": topic},
            points=Filter(must=[FieldCondition(key="video_id", match=MatchValue(value=vid))]),
            wait=True,
        )

    if QDRANT_URL:
        client.create_payload_index(
            collection_name=name,
            field_name="topic",
            field_schema=PayloadSchemaType.KEYWORD,
        )

    return {"collection": name, "videos": len(vid_titles), "chunks": total_chunks, "topics": topic_videos}


def stats() -> dict:
    client = get_client()
    name = ensure_collection() if _use_bundle() else collection_name()

    if not client.collection_exists(name):
        return {"collection": name, "exists": False, "chunks": 0, "videos": {}}

    info = client.get_collection(name)
    videos: dict[str, dict] = {}

    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=name,
            limit=512,
            offset=offset,
            with_payload=["video_id", "video_title"],
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            vid = payload.get("video_id", "?")
            entry = videos.setdefault(vid, {"title": payload.get("video_title", "?"), "chunks": 0})
            entry["chunks"] += 1
        if offset is None:
            break

    return {
        "collection": name,
        "exists": True,
        "chunks": info.points_count or 0,
        "dim": get_embedder().dim,
        "embed_model": get_embedder().name,
        "videos": videos,
    }


def export_vectors(path: Path) -> dict:
    """Export all stored vectors + payloads to a compressed .npz for instant cloud upload."""
    import numpy as np

    client = get_client()
    name = collection_name()
    vectors, payloads = [], []

    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=name,
            limit=512,
            offset=offset,
            with_payload=True,
            with_vectors=True,
        )
        for point in points:
            vectors.append(point.vector)
            payloads.append(point.payload)
        if offset is None:
            break

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        vectors=np.array(vectors, dtype=np.float16),
        payloads=np.array(json.dumps(payloads)),
        model=np.array(get_embedder().name),
        dim=np.array(get_embedder().dim),
    )
    return {"count": len(vectors), "mb": path.stat().st_size / 1024 / 1024}


def import_vectors(path: Path, batch_size: int = UPSERT_BATCH) -> dict:
    """Load a .npz exported by export_vectors straight into Qdrant without re-embedding."""
    import numpy as np

    data = np.load(path, allow_pickle=False)
    model = str(data["model"])
    if model != get_embedder().name:
        raise RuntimeError(
            f"These vectors were built with {model}, but STRIVER_EMBED_MODEL is "
            f"{get_embedder().name}. Set STRIVER_EMBED_MODEL={model} or reindex."
        )

    vectors = data["vectors"].astype("float32")
    payloads = json.loads(str(data["payloads"]))
    name = ensure_collection()
    client = get_client()

    for start in range(0, len(vectors), batch_size):
        chunk_payloads = payloads[start : start + batch_size]
        points = [
            PointStruct(
                id=str(uuid.uuid5(_NAMESPACE, p["chunk_id"])),
                vector=v.tolist(),
                payload=p,
            )
            for v, p in zip(vectors[start : start + batch_size], chunk_payloads)
        ]
        client.upsert(collection_name=name, points=points, wait=True)

    return {"count": len(vectors), "model": model}
