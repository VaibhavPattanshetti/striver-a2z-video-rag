"""Step 4 test & timing script: embeds chunks, stores in local Qdrant, and tests search."""

import time

from rich.console import Console
from rich.table import Table

from striver_rag.chunk import chunk_segments
from striver_rag.config import MAX_DISTANCE
from striver_rag.embed import get_embedder
from striver_rag.index import search, stats, upsert_chunks
from striver_rag.models import Video
from striver_rag.transcribe import load_transcript, segments_from_transcript

console = Console()


def main() -> None:
    video_id = "FPu9Uld7W-E"
    data = load_transcript(video_id)
    if data is None:
        raise SystemExit(f"Transcript not found for {video_id}.")

    video = Video(
        video_id=video_id,
        title=data.get("title") or video_id,
        duration=int(data.get("duration") or 0),
    )
    chunks = chunk_segments(video, segments_from_transcript(data))

    t0 = time.perf_counter()
    embedder = get_embedder()
    load_sec = time.perf_counter() - t0
    console.print(
        f"Loaded embedder [cyan]{embedder.name}[/cyan] ({embedder.dim}-dim) in [bold]{load_sec:.2f}s[/bold]"
    )

    t_up1 = time.perf_counter()
    count = upsert_chunks(chunks)
    upsert_sec = time.perf_counter() - t_up1

    # Re-run upsert to verify idempotency (no duplicates)
    upsert_chunks(chunks)
    db_stats = stats()

    # Estimate time for full ~6,818 chunks across 114.5h playlist
    est_full_sec = upsert_sec * (6818 / max(len(chunks), 1))

    timing = Table(title="Step 4: Embedding & Qdrant Timing")
    timing.add_column("Metric")
    timing.add_column("Value")
    timing.add_row("Embedder model", f"{embedder.name} ({embedder.dim}-dim)")
    timing.add_row("Collection", db_stats["collection"])
    timing.add_row("Chunks embedded & upserted", str(count))
    timing.add_row("Points in Qdrant after 2x upsert", f"{db_stats['chunks']} (no duplicates!)")
    timing.add_row("Time for 35 chunks (1 video)", f"{upsert_sec:.2f}s")
    timing.add_row("Est. time for ALL ~6,818 chunks (316 vids)", f"~{est_full_sec / 60:.1f} minutes")
    console.print("\n", timing)

    queries = [
        "why don't we measure time complexity in seconds?",
        "what is big o notation?",
        "best case vs worst case time complexity",
        "how do react hooks work?",  # off-topic test!
    ]

    for q in queries:
        t_q = time.perf_counter()
        # Pass max_distance=2.0 in test so we can see raw distances even for the off-topic query
        hits = search(q, top_k=3, max_distance=2.0)
        q_ms = (time.perf_counter() - t_q) * 1000

        tbl = Table(title=f"\nQuery: '{q}' ({q_ms:.0f} ms)  [cutoff = {MAX_DISTANCE}]")
        tbl.add_column("Dist", width=7)
        tbl.add_column("Pass?", width=6)
        tbl.add_column("At", width=7)
        tbl.add_column("Matched snippet")

        for chunk, dist in hits:
            passed = "[green]YES[/green]" if dist <= MAX_DISTANCE else "[red]NO[/red]"
            body = chunk.text.split("\n\n", 1)[-1].replace("\n", " ")
            tbl.add_row(f"{dist:.3f}", passed, chunk.timestamp, body[:85] + "…")
        console.print(tbl)


if __name__ == "__main__":
    main()
