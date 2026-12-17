"""Golden-set evaluation for retrieval (Hit@1, Hit@K, MRR) and refusal safety."""

import json
import time
from pathlib import Path

from striver_rag.answer import answer, retrieve_only
from striver_rag.config import EMBED_MODEL, MAX_DISTANCE, PROJECT_ROOT, TITLE_BOOST
from striver_rag.index import collection_name

DEFAULT_GOLDEN = PROJECT_ROOT / "eval" / "golden.json"


def load_golden(path: str | Path = DEFAULT_GOLDEN) -> list[dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No golden set found at {path}")
    entries = json.loads(path.read_text(encoding="utf-8"))
    return [e for e in entries if isinstance(e, dict) and not str(e.get("q", "")).startswith("_")]


def _is_chunk_hit(chunk, expected_id: str, around: int | None, tolerance: int) -> bool:
    if chunk.video_id != expected_id:
        return False
    if around is None:
        return True
    lo, hi = around - tolerance, around + tolerance
    return chunk.start_sec <= hi and chunk.end_sec >= lo


def _check_retrieval(entry: dict, k: int) -> dict:
    t0 = time.perf_counter()
    hits = retrieve_only(entry["q"], top_k=k)
    search_ms = (time.perf_counter() - t0) * 1000

    expected_id = entry["expect_video_id"]
    around = entry.get("expect_around_sec")
    tolerance = int(entry.get("tolerance_sec", 120))

    video_hit = any(chunk.video_id == expected_id for chunk, _ in hits)

    first_hit_rank = None
    for rank, (chunk, _) in enumerate(hits, start=1):
        if _is_chunk_hit(chunk, expected_id, around, tolerance):
            first_hit_rank = rank
            break

    hit_at_1 = first_hit_rank == 1
    hit_at_k = first_hit_rank is not None
    rr = 1.0 / first_hit_rank if first_hit_rank is not None else 0.0
    top1_dist = round(hits[0][1], 4) if hits else None

    return {
        "q": entry["q"],
        "kind": "retrieval",
        "hit": hit_at_k,
        "hit_at_1": hit_at_1,
        "video_hit": video_hit,
        "rr": rr,
        "rank": first_hit_rank,
        "top1_distance": top1_dist,
        "search_ms": round(search_ms, 1),
        "expected": expected_id,
        "expect_around_sec": around,
        "got": [
            {
                "video_id": chunk.video_id,
                "title": chunk.video_title,
                "timestamp": chunk.timestamp,
                "start_sec": chunk.start_sec,
                "end_sec": chunk.end_sec,
                "distance": round(distance, 4),
            }
            for chunk, distance in hits
        ],
    }


def _check_refusal(entry: dict, k: int) -> dict:
    raw_hits = retrieve_only(entry["q"], top_k=1)
    min_raw_dist = round(raw_hits[0][1], 4) if raw_hits else None

    result = answer(entry["q"], top_k=k)
    refused = not result["grounded"]
    return {
        "q": entry["q"],
        "kind": "refusal",
        "hit": refused,
        "answer": result["answer"],
        "retrieved": result["retrieved"],
        "min_distance": min_raw_dist,
        "blocked_by_guard1": result["retrieved"] == 0,
    }


def run_eval(path: str | Path = DEFAULT_GOLDEN, k: int = 5) -> dict:
    entries = load_golden(path)
    if not entries:
        return {
            "n": 0,
            f"hit_rate_at_{k}": 0.0,
            "results": [],
            "misses": [],
            "max_distance": MAX_DISTANCE,
        }

    results = []
    for entry in entries:
        if entry.get("expect_refusal"):
            results.append(_check_refusal(entry, k))
        else:
            results.append(_check_retrieval(entry, k))

    retrieval = [r for r in results if r["kind"] == "retrieval"]
    refusal = [r for r in results if r["kind"] == "refusal"]
    overall_hits = sum(1 for r in results if r["hit"])

    summary = {
        "n": len(results),
        "n_retrieval": len(retrieval),
        "n_refusal": len(refusal),
        "embed_model": EMBED_MODEL,
        "collection": collection_name(),
        "max_distance": MAX_DISTANCE,
        "title_boost": TITLE_BOOST,
        f"hit_rate_at_{k}": round(overall_hits / len(results), 4),
        "results": results,
        "misses": [r for r in results if not r["hit"]],
        "top1_misses": [r for r in retrieval if not r["hit_at_1"]],
    }

    if retrieval:
        summary["hit_at_1"] = round(sum(1 for r in retrieval if r["hit_at_1"]) / len(retrieval), 4)
        summary["retrieval_hit_rate"] = round(sum(1 for r in retrieval if r["hit"]) / len(retrieval), 4)
        summary["video_hit_rate"] = round(sum(1 for r in retrieval if r["video_hit"]) / len(retrieval), 4)
        summary["mrr"] = round(sum(r["rr"] for r in retrieval) / len(retrieval), 4)
        summary["avg_search_ms"] = round(sum(r["search_ms"] for r in retrieval) / len(retrieval), 1)
        dists = [r["top1_distance"] for r in retrieval if r["top1_distance"] is not None]
        if dists:
            summary["on_topic_dist_range"] = (min(dists), max(dists))
            summary["false_refusal_count"] = sum(1 for d in dists if d > MAX_DISTANCE)

    if refusal:
        summary["refusal_rate"] = round(sum(1 for r in refusal if r["hit"]) / len(refusal), 4)
        summary["guard1_blocks"] = sum(1 for r in refusal if r["blocked_by_guard1"])
        off_dists = [r["min_distance"] for r in refusal if r["min_distance"] is not None]
        if off_dists:
            summary["off_topic_dist_range"] = (min(off_dists), max(off_dists))

    return summary
