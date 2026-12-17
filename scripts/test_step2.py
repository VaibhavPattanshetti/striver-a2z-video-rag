"""Step 2 benchmark & comparison script:
1. Lists Striver's A2Z playlist and prints total video count + hours.
2. Tests 1 video with BOTH YouTube Captions and faster-whisper (with exact timing).
3. Prints side-by-side excerpts so we can compare accuracy vs speed.
"""

import argparse
import time

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from striver_rag.config import COMPARE_DIR, PLAYLIST_URL, WHISPER_BATCH, WHISPER_MODEL
from striver_rag.models import Segment, format_timestamp
from striver_rag.playlist import fetch_youtube_captions, list_playlist
from striver_rag.transcribe import (
    _resolve_device,
    get_batched_model,
    transcribe_with_whisper,
    write_transcript,
)

console = Console()


def _preview_segments(segments: list[Segment], max_seconds: int = 180) -> list[Segment]:
    return [s for s in segments if s.start <= max_seconds]


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2: Playlist + Whisper vs Captions test")
    parser.add_argument("--playlist", default=PLAYLIST_URL, help="YouTube playlist URL")
    parser.add_argument("--index", type=int, default=0, help="0-based video index in playlist")
    parser.add_argument("--preview-sec", type=int, default=180, help="Seconds of text to compare")
    parser.add_argument("--force", action="store_true", help="Re-run Whisper even if cached")
    args = parser.parse_args()

    console.print(f"[bold]Fetching playlist:[/bold] {args.playlist}")
    t0 = time.perf_counter()
    videos = list_playlist(args.playlist)
    list_sec = time.perf_counter() - t0

    total_sec = sum(v.duration for v in videos)
    console.print(
        f"Found [bold green]{len(videos)}[/bold green] videos "
        f"([bold]{total_sec / 3600:.1f} hours[/bold] total) in {list_sec:.1f}s.\n"
    )

    console.print("[bold]First 5 videos in playlist:[/bold]")
    for idx, v in enumerate(videos[:5]):
        console.print(f"  [{idx}] {v.title} ({format_timestamp(v.duration)}) [{v.video_id}]")

    if args.index >= len(videos):
        raise SystemExit(f"Index {args.index} out of range (playlist has {len(videos)} videos)")

    video = videos[args.index]
    console.print(
        f"\n[bold cyan]Testing video [{args.index}]:[/bold cyan] "
        f"{video.title} ({format_timestamp(video.duration)})"
    )

    # 1. Test YouTube Captions
    console.print("\n[bold]1) Fetching YouTube Captions...[/bold]")
    t_cap = time.perf_counter()
    cap_segments, cap_file = fetch_youtube_captions(video)
    cap_elapsed = time.perf_counter() - t_cap
    if cap_segments:
        write_transcript(
            video=video,
            segments=cap_segments,
            source="youtube_captions",
            language="en",
            model_name=cap_file or "yt-captions",
            elapsed_seconds=cap_elapsed,
            directory=COMPARE_DIR,
        )
        console.print(
            f"  [green]Captions found[/green] ({cap_file}): {len(cap_segments)} segments "
            f"in [bold]{cap_elapsed:.2f}s[/bold]"
        )
    else:
        console.print(f"  [yellow]No YouTube captions found[/yellow] ({cap_elapsed:.2f}s)")

    # 2. Load Whisper model separately so we measure pure transcription speed vs model load
    device, compute = _resolve_device()
    console.print(
        f"\n[bold]2) Loading faster-whisper[/bold] ({WHISPER_MODEL}, device={device}, "
        f"compute={compute}, batch={WHISPER_BATCH})..."
    )
    t_load = time.perf_counter()
    if WHISPER_BATCH > 0:
        get_batched_model(WHISPER_MODEL)
    load_sec = time.perf_counter() - t_load
    console.print(f"  Model ready in [bold]{load_sec:.2f}s[/bold]")

    console.print("[bold]   Transcribing audio with faster-whisper...[/bold]")
    w_segments, timing = transcribe_with_whisper(video, force=args.force)
    whisper_sec = timing["elapsed_sec"]
    vid_sec = timing["duration_sec"] or video.duration or 1
    speed_x = vid_sec / whisper_sec if whisper_sec > 0 else 0
    est_playlist_hours = (total_sec / speed_x / 3600) if speed_x > 0 else 0

    summary = Table(title="Step 2 Timing & Playlist Estimate")
    summary.add_column("Method")
    summary.add_column("Segments")
    summary.add_column("This Video Time")
    summary.add_column("Speed")
    summary.add_column(f"Estimated Full Playlist ({len(videos)} vids)")

    summary.add_row(
        "YouTube Captions",
        str(len(cap_segments)),
        f"{cap_elapsed:.2f}s",
        f"{vid_sec / max(cap_elapsed, 0.01):.0f}x realtime",
        f"~{(len(videos) * cap_elapsed) / 60:.1f} min (if all have captions)",
    )
    summary.add_row(
        f"Whisper ({WHISPER_MODEL} on {device})",
        str(len(w_segments)),
        f"{whisper_sec:.1f}s (dl: {timing.get('download_sec', 0):.1f}s)",
        f"{speed_x:.1f}x realtime",
        f"~{est_playlist_hours:.1f} hours",
    )
    console.print("\n", summary)

    # 3. Side-by-side preview of the first N seconds
    cap_preview = " ".join(s.text for s in _preview_segments(cap_segments, args.preview_sec))
    w_preview = " ".join(s.text for s in _preview_segments(w_segments, args.preview_sec))

    console.print(
        Panel(
            cap_preview[:1500] or "[No captions available]",
            title=f"YouTube Captions (first {args.preview_sec}s)",
            border_style="cyan",
        )
    )
    console.print(
        Panel(
            w_preview[:1500] or "[Empty]",
            title=f"faster-whisper {WHISPER_MODEL} (first {args.preview_sec}s)",
            border_style="green",
        )
    )


if __name__ == "__main__":
    main()
