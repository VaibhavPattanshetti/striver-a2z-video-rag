"""Benchmark faster-whisper large-v3 with int8_float16 + batch=8 on RTX 3050 6GB.

Monitors peak GPU VRAM and utilization via nvidia-smi and always deletes audio afterward.
"""

import subprocess
import threading
import time

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from striver_rag.models import Segment, Video, format_timestamp
from striver_rag.playlist import delete_audio, download_audio
from striver_rag.transcribe import _register_cuda_dlls, load_transcript

console = Console()


def _poll_gpu(stop_event: threading.Event, samples: list[tuple[int, int]]) -> None:
    while not stop_event.is_set():
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=3,
            ).strip()
            if out:
                util_s, mem_s = out.splitlines()[0].split(",")
                samples.append((int(util_s.strip()), int(mem_s.strip())))
        except Exception:
            pass
        stop_event.wait(3.0)


def main() -> None:
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    _register_cuda_dlls()

    video = Video(
        video_id="FPu9Uld7W-E",
        title="Time and Space Complexity - Strivers A2Z DSA Course",
        duration=2116,
    )
    baseline = load_transcript(video.video_id)
    base_sec = baseline.get("transcribe_seconds", 97.47) if baseline else 97.47

    console.print(f"[bold]Benchmark video:[/bold] {video.title} ({format_timestamp(video.duration)})")
    console.print("[bold]Downloading audio temporarily...[/bold]")
    audio_path = download_audio(video)

    samples: list[tuple[int, int]] = []
    stop_event = threading.Event()
    monitor = threading.Thread(target=_poll_gpu, args=(stop_event, samples), daemon=True)

    try:
        t_load = time.perf_counter()
        model = WhisperModel("large-v3", device="cuda", compute_type="int8_float16")
        batched = BatchedInferencePipeline(model=model)
        load_sec = time.perf_counter() - t_load
        console.print(f"Model loaded (int8_float16) in [bold]{load_sec:.2f}s[/bold]")

        monitor.start()
        t0 = time.perf_counter()
        raw_segments, _ = batched.transcribe(
            str(audio_path),
            language="en",
            beam_size=5,
            batch_size=8,
            vad_filter=True,
        )
        segments = [
            Segment(start=float(s.start), end=float(s.end), text=s.text.strip())
            for s in raw_segments
            if s.text and s.text.strip()
        ]
        elapsed = time.perf_counter() - t0
    finally:
        stop_event.set()
        monitor.join(timeout=2)
        delete_audio(video.video_id)
        console.print("[dim]Temporary audio deleted.[/dim]\n")

    peak_util = max((u for u, _ in samples), default=0)
    avg_util = sum(u for u, _ in samples) / len(samples) if samples else 0
    peak_vram = max((m for _, m in samples), default=0)

    total_playlist_sec = 114.5 * 3600
    base_speed = video.duration / base_sec
    new_speed = video.duration / elapsed

    table = Table(title="RTX 3050 6GB: float16 (batch=4) vs int8_float16 (batch=8)")
    table.add_column("Config")
    table.add_column("35-min Video")
    table.add_column("Speed")
    table.add_column("Est. 114.5h Playlist")
    table.add_column("GPU Peak Stats")

    table.add_row(
        "large-v3 float16, batch=4",
        f"{base_sec:.1f}s",
        f"{base_speed:.1f}x realtime",
        f"{total_playlist_sec / base_speed / 3600:.2f} hours",
        "(previous baseline)",
    )
    table.add_row(
        "large-v3 int8_float16, batch=8",
        f"{elapsed:.1f}s",
        f"{new_speed:.1f}x realtime",
        f"{total_playlist_sec / new_speed / 3600:.2f} hours",
        f"Avg {avg_util:.0f}% / Peak {peak_util}% GPU, Peak {peak_vram} MiB / 6144 MiB",
    )
    console.print(table)

    preview = " ".join(s.text for s in segments[:4])
    console.print(Panel(preview[:800], title="Accuracy Check (int8_float16, batch=8)", border_style="green"))


if __name__ == "__main__":
    main()
