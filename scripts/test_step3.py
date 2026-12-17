"""Step 3 test & timing script: turns our cached transcript into 75s chunks."""

import time

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from striver_rag.chunk import chunk_segments
from striver_rag.models import Video, format_timestamp
from striver_rag.transcribe import load_transcript, segments_from_transcript

console = Console()


def main() -> None:
    video_id = "FPu9Uld7W-E"
    data = load_transcript(video_id)
    if data is None:
        raise SystemExit(f"Cached transcript not found for {video_id}. Run Step 2 first.")

    video = Video(
        video_id=video_id,
        title=data.get("title") or video_id,
        duration=int(data.get("duration") or 0),
    )
    segments = segments_from_transcript(data)

    # Time 1 run and 200 runs so millisecond timing is accurate.
    t0 = time.perf_counter()
    chunks = chunk_segments(video, segments)
    single_ms = (time.perf_counter() - t0) * 1000

    t_bench = time.perf_counter()
    for _ in range(200):
        chunk_segments(video, segments)
    avg_ms = ((time.perf_counter() - t_bench) / 200) * 1000

    # Estimate across full 114.5h playlist (scaled by audio hours)
    vid_hours = video.duration / 3600
    est_total_sec = (avg_ms / 1000) * (114.5 / vid_hours)
    est_total_chunks = int(len(chunks) * (114.5 / vid_hours))

    avg_dur = sum(c.end_sec - c.start_sec for c in chunks) / len(chunks)
    avg_words = sum(len(c.text.split()) for c in chunks) / len(chunks)

    summary = Table(title="Step 3: Time-Window Chunking Results")
    summary.add_column("Metric")
    summary.add_column("Value")
    summary.add_row("Video", f"{video.title} ({format_timestamp(video.duration)})")
    summary.add_row("Raw Whisper segments", str(len(segments)))
    summary.add_row("Generated chunks (~75s)", str(len(chunks)))
    summary.add_row("Avg chunk duration", f"{avg_dur:.1f} sec")
    summary.add_row("Avg words per chunk", f"{avg_words:.0f} words")
    summary.add_row("Time for this 35-min video", f"{single_ms:.2f} ms (avg {avg_ms:.2f} ms)")
    summary.add_row("Est. time for ALL 114.5h (316 vids)", f"~{est_total_sec:.2f} seconds total!")
    summary.add_row("Est. chunks across full playlist", f"~{est_total_chunks:,} chunks")
    console.print(summary)

    preview_table = Table(title="\nFirst 6 Chunks (Notice the Overlap & 5s Rewind Links)")
    preview_table.add_column("#", width=3)
    preview_table.add_column("Chunk ID", width=16)
    preview_table.add_column("Window", width=15)
    preview_table.add_column("Jump Link", width=10)
    preview_table.add_column("Words", justify="right", width=6)
    preview_table.add_column("First words")

    for idx, c in enumerate(chunks[:6], start=1):
        body = c.text.split("\n\n", 1)[-1]
        preview_table.add_row(
            str(idx),
            c.chunk_id,
            f"{format_timestamp(c.start_sec)}–{format_timestamp(c.end_sec)}",
            c.timestamp,
            str(len(c.text.split())),
            body[:65].replace("\n", " ") + "…",
        )
    console.print(preview_table)

    console.print(
        Panel(
            f"[bold]URL:[/bold] {chunks[1].url}\n"
            f"[bold]Point UUID:[/bold] {chunks[1].point_id}\n\n"
            f"{chunks[1].text}",
            title="Full Sample: Chunk #2 (Title Prefix + Body)",
            border_style="cyan",
        )
    )


if __name__ == "__main__":
    main()
