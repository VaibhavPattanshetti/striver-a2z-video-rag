"""Typer CLI entrypoint for Striver's A2Z DSA Sheet RAG.

Commands:
    striver-rag preflight
    striver-rag ingest [--batch-videos 60] [--batch-minutes 60] [--limit N]
    striver-rag search "question"
    striver-rag ask "question"
    striver-rag stats
    striver-rag progress
    striver-rag reindex [--replace]
    striver-rag export-vectors
    striver-rag load
    striver-rag clean-audio
    striver-rag serve
"""

import os
import subprocess
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from striver_rag import config
from striver_rag.answer import answer as answer_question
from striver_rag.answer import retrieve_only
from striver_rag.chunk import chunk_segments
from striver_rag.embed import get_embedder
from striver_rag.evaluate import DEFAULT_GOLDEN, run_eval
from striver_rag.index import (
    delete_video,
    ensure_collection,
    export_vectors,
    get_client,
    import_vectors,
    indexed_video_ids,
    stats as index_stats,
    upsert_chunks,
)
from striver_rag.models import Video, format_timestamp
from striver_rag.playlist import delete_audio, download_audio, list_playlist
from striver_rag.transcribe import (
    load_transcript,
    run_whisper,
    segments_from_transcript,
    transcribe_with_whisper,
    transcript_path,
)
from striver_rag.util import network_up, wait_for_network

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

app = typer.Typer(add_completion=False, help="Timestamp-level RAG over Striver's A2Z DSA Sheet.")
console = Console()

MAX_NETWORK_RETRIES = 20


def _progress() -> Progress:
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    )


def _cached_ids() -> list[str]:
    return sorted(p.stem for p in config.TRANSCRIPT_DIR.glob("*.json"))


def _gpu_health() -> str | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip()
        if out:
            temp, used, total = [x.strip() for x in out.splitlines()[0].split(",")]
            return f"GPU temp {temp}°C | VRAM {used}/{total} MiB"
    except Exception:
        pass
    return None


def _cancel_prefetch(prefetched: tuple[str, Future] | None) -> None:
    """Wait briefly and clean up any unused prefetched audio file."""
    if prefetched is None:
        return
    vid, fut = prefetched
    try:
        if not fut.done():
            fut.cancel()
        else:
            fut.result(timeout=1)
    except Exception:
        pass
    delete_audio(vid)


@app.command()
def ingest(
    playlist: str = typer.Option(config.PLAYLIST_URL, "--playlist", "-p", help="Playlist URL."),
    limit: int = typer.Option(0, "--limit", "-n", help="Process at most N pending videos (0 = no cap)."),
    batch_videos: int = typer.Option(
        60, "--batch-videos", help="Stop cleanly after N new videos in this batch (0 = no cap)."
    ),
    batch_minutes: float = typer.Option(
        60.0, "--batch-minutes", help="Stop cleanly after M minutes in this batch (0 = no cap)."
    ),
    skip_transcribe: bool = typer.Option(
        False, "--skip-transcribe", help="Only index videos that already have cached transcripts."
    ),
    keep_audio: bool = typer.Option(False, "--keep-audio", help="Keep downloaded audio files."),
    force: bool = typer.Option(False, "--force", help="Re-transcribe even if cached."),
    stop_after_failures: int = typer.Option(
        5, "--stop-after-failures", help="Abort if this many videos fail back-to-back."
    ),
):
    """Download, transcribe, chunk, and index in safe batches. Safe to stop and resume."""
    console.print(f"[bold]Listing playlist:[/bold] {playlist}")
    videos = list_playlist(playlist)
    console.print(f"Found [bold]{len(videos)}[/bold] videos in playlist.")

    already_indexed = set() if force else indexed_video_ids()
    # Build the queue of videos that still need work
    pending: list[Video] = []
    already_done = 0
    for v in videos:
        cached = None if force else load_transcript(v.video_id)
        if cached is not None and v.video_id in already_indexed:
            already_done += 1
            continue
        if skip_transcribe and cached is None:
            continue
        pending.append(v)

    if limit > 0:
        pending = pending[:limit]

    console.print(
        f"[dim]Already complete: {already_done}/{len(videos)} | "
        f"Pending in queue: {len(pending)}[/dim]\n"
    )
    if not pending:
        console.print("[bold green]All playlist videos are already transcribed and indexed![/bold green]")
        return

    batch_start = time.monotonic()
    new_done = 0
    indexed_chunks = 0
    failures: list[tuple[str, str]] = []
    consecutive_failures = 0
    aborted = False
    stopped_reason = "queue finished"

    prefetched: tuple[str, Future] | None = None

    with ThreadPoolExecutor(max_workers=1) as pool, _progress() as progress:
        task = progress.add_task("Ingesting", total=len(pending))

        for idx, video in enumerate(pending):
            progress.update(task, description=f"[cyan]{video.title[:48]}")
            network_retries = 0

            # Decide whether to prefetch the NEXT video's audio while this one transcribes.
            will_hit_video_cap = batch_videos > 0 and (new_done + 1) >= batch_videos
            will_hit_time_cap = batch_minutes > 0 and (time.monotonic() - batch_start) >= (batch_minutes * 60)
            next_video = (
                pending[idx + 1]
                if (idx + 1 < len(pending) and not will_hit_video_cap and not will_hit_time_cap)
                else None
            )

            while True:
                try:
                    cached = None if force else load_transcript(video.video_id)

                    # Start prefetching next uncached video while GPU works on current one
                    if (
                        cached is None
                        and next_video is not None
                        and prefetched is None
                        and load_transcript(next_video.video_id) is None
                    ):
                        prefetched = (next_video.video_id, pool.submit(download_audio, next_video, False))

                    if cached is not None:
                        segments = segments_from_transcript(cached)
                        video.title = cached.get("title") or video.title
                        src_note = "cached"
                    else:
                        # If we prefetched this video's audio, wait for that download to finish first
                        if prefetched is not None and prefetched[0] == video.video_id:
                            try:
                                prefetched[1].result()
                            finally:
                                prefetched = None

                        segments, timing = transcribe_with_whisper(
                            video, force=force, keep_audio=keep_audio
                        )
                        src_note = f"{timing['elapsed_sec']:.0f}s"

                    chunks = chunk_segments(video, segments)
                    if chunks:
                        upsert_chunks(chunks)
                        indexed_chunks += len(chunks)

                    consecutive_failures = 0
                    new_done += 1
                    progress.console.print(
                        f"  [green]ok[/green] {video.title[:50]} — {len(chunks)} chunks ({src_note})"
                    )
                    break

                except KeyboardInterrupt:
                    aborted = True
                    stopped_reason = "interrupted by user (Ctrl-C)"
                    progress.console.print("\n[yellow]Interrupted — finished videos are saved safely.[/yellow]")
                    if not keep_audio:
                        delete_audio(video.video_id)
                        _cancel_prefetch(prefetched)
                        prefetched = None
                    break

                except Exception as exc:
                    if not network_up() and network_retries < MAX_NETWORK_RETRIES:
                        network_retries += 1
                        progress.console.print(
                            f"  [yellow]offline[/yellow] {video.title[:42]} — waiting for network"
                        )
                        if wait_for_network(
                            on_wait=lambda m: progress.console.print(f"  [dim]network: {m}[/dim]")
                        ):
                            continue

                    if not keep_audio:
                        delete_audio(video.video_id)
                    failures.append((video.title, str(exc)))
                    consecutive_failures += 1
                    progress.console.print(f"  [red]fail[/red] {video.title[:50]} — {exc}")

                    if stop_after_failures and consecutive_failures >= stop_after_failures:
                        aborted = True
                        stopped_reason = f"{consecutive_failures} consecutive failures"
                    break

            progress.advance(task)
            if aborted:
                break

            # Batch boundaries: only checked AFTER a video finishes cleanly!
            elapsed_min = (time.monotonic() - batch_start) / 60.0
            if batch_videos > 0 and new_done >= batch_videos:
                stopped_reason = f"batch video cap reached ({new_done} videos)"
                break
            if batch_minutes > 0 and elapsed_min >= batch_minutes:
                stopped_reason = f"batch time cap reached ({elapsed_min:.1f} min)"
                break

        if not keep_audio and prefetched is not None:
            _cancel_prefetch(prefetched)

    elapsed_total = (time.monotonic() - batch_start) / 60.0
    total_done_now = already_done + new_done
    remaining = len(videos) - total_done_now

    console.print(
        f"\n[bold green]Batch finished ({stopped_reason})[/bold green] in {elapsed_total:.1f} min."
    )
    console.print(
        f"This batch: [bold]{new_done}[/bold] video(s), [bold]{indexed_chunks}[/bold] chunks indexed."
    )
    console.print(
        f"Overall progress: [bold]{total_done_now}/{len(videos)}[/bold] videos complete "
        f"({remaining} remaining)."
    )
    health = _gpu_health()
    if health:
        console.print(f"[dim]{health}[/dim]")
    if failures:
        console.print(f"[bold red]{len(failures)} failure(s):[/bold red]")
        for title, err in failures:
            console.print(f"  • {title[:52]} — {err[:100]}")


@app.command()
def reindex(
    replace: bool = typer.Option(False, "--replace", help="Delete existing chunks per video first."),
):
    """Re-chunk and re-embed all cached transcripts without re-running Whisper."""
    ids = _cached_ids()
    if not ids:
        console.print("[yellow]No cached transcripts found.[/yellow]")
        raise typer.Exit(1)

    console.print(f"Rebuilding Qdrant index from [bold]{len(ids)}[/bold] cached transcripts...")
    total = 0
    with _progress() as progress:
        task = progress.add_task("Reindexing", total=len(ids))
        for vid in ids:
            data = load_transcript(vid)
            if data is None:
                progress.advance(task)
                continue
            video = Video(
                video_id=vid,
                title=data.get("title") or vid,
                duration=int(data.get("duration") or 0),
            )
            progress.update(task, description=f"[cyan]{video.title[:48]}")
            if replace:
                delete_video(vid)
            chunks = chunk_segments(video, segments_from_transcript(data))
            if chunks:
                upsert_chunks(chunks)
                total += len(chunks)
            progress.advance(task)

    console.print(f"\n[bold green]Reindexed {total} chunks.[/bold green]")


@app.command()
def search(
    question: str = typer.Argument(..., help="Search query in English."),
    top_k: int = typer.Option(config.TOP_K, "--top-k", "-k"),
):
    """Instant timestamp retrieval (no LLM)."""
    hits = retrieve_only(question, top_k=top_k)
    if not hits:
        console.print("[yellow]Nothing retrieved. Is the index populated?[/yellow]")
        return

    table = Table(title=f"Top {len(hits)} (cutoff = {config.MAX_DISTANCE})")
    table.add_column("Dist", width=6)
    table.add_column("Lecture")
    table.add_column("At", width=8)
    table.add_column("Text")

    for chunk, distance in hits:
        body = chunk.text.split("\n\n", 1)[-1].replace("\n", " ")
        colour = "green" if distance <= config.MAX_DISTANCE else "red"
        table.add_row(
            f"[{colour}]{distance:.3f}[/{colour}]",
            chunk.video_title[:36],
            chunk.timestamp,
            body[:85] + "…",
        )
    console.print(table)


@app.command()
def ask(
    question: str = typer.Argument(..., help="Your DSA question in English."),
    top_k: int = typer.Option(config.TOP_K, "--top-k", "-k"),
    video: str = typer.Option("", "--video", help="Restrict search to one video ID."),
):
    """Get a grounded answer with clickable YouTube timestamp links."""
    result = answer_question(question, top_k=top_k, video_id=video or None)
    style = "green" if result["grounded"] else "yellow"
    console.print(Panel(result["answer"], title="Answer", border_style=style))

    if not result["citations"]:
        console.print(f"[dim]No grounded citations (retrieved {result['retrieved']} chunk(s)).[/dim]")
        return

    table = Table(title="Sources")
    table.add_column("#", width=3)
    table.add_column("Lecture")
    table.add_column("At", width=8)
    table.add_column("Jump")
    for idx, c in enumerate(result["citations"], start=1):
        table.add_row(f"[{idx}]", c["title"][:48], c["timestamp"], f"[link={c['url']}]▸ open[/link]")
    console.print(table)


@app.command()
def progress(
    playlist: str = typer.Option(config.PLAYLIST_URL, "--playlist", "-p"),
):
    """Read-only progress check (safe to run while ingest is active)."""
    ids = _cached_ids()
    if not ids:
        console.print("[yellow]No transcripts cached yet.[/yellow]")
        return

    done_min = 0.0
    for vid in ids:
        data = load_transcript(vid)
        if data and data.get("segments"):
            done_min += data["segments"][-1]["end"] / 60.0

    console.print(f"Cached transcripts: [bold]{len(ids)}[/bold]")
    console.print(f"Audio transcribed:  [bold]{done_min / 60:.1f} hours[/bold]")

    if playlist:
        videos = list_playlist(playlist)
        total_min = sum(v.duration for v in videos) / 60.0
        pct = (done_min / total_min * 100) if total_min else 0
        console.print(f"Playlist progress:  [bold]{len(ids)}/{len(videos)}[/bold] videos ({pct:.1f}% of audio)")


@app.command()
def stats():
    """Show what is currently stored in Qdrant."""
    info = index_stats()
    console.print(f"Collection:      [bold]{info['collection']}[/bold]")
    console.print(f"Embedding model: [cyan]{config.EMBED_MODEL}[/cyan]")
    console.print(f"Transcripts:     {len(_cached_ids())} cached in {config.TRANSCRIPT_DIR}")
    if not info["exists"]:
        console.print("[yellow]Collection does not exist yet.[/yellow]")
        return
    console.print(f"Chunks indexed:  [bold]{info['chunks']}[/bold] ({info['dim']}-dim)")
    console.print(f"Videos indexed:  [bold]{len(info['videos'])}[/bold]")


@app.command(name="eval")
def eval_cmd(
    path: Path = typer.Option(DEFAULT_GOLDEN, "--path", help="Golden set JSON path."),
    k: int = typer.Option(5, "--k", help="Top-K depth to score."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show details of misses."),
):
    """Score Hit@1, Hit@K, MRR, and Refusal Rate against eval/golden.json."""
    t0 = time.perf_counter()
    report = run_eval(path, k=k)
    elapsed = time.perf_counter() - t0
    if report["n"] == 0:
        console.print(f"[yellow]No entries found in {path}.[/yellow]")
        raise typer.Exit(1)

    h1 = report.get("hit_at_1", 0.0)
    hk = report.get("retrieval_hit_rate", 0.0)
    vh = report.get("video_hit_rate", 0.0)
    mrr = report.get("mrr", 0.0)
    ref = report.get("refusal_rate", 0.0)
    on_lo, on_hi = report.get("on_topic_dist_range", (0.0, 0.0))
    off_lo, off_hi = report.get("off_topic_dist_range", (0.0, 0.0))

    console.print(
        Panel(
            f"[bold]Model:[/bold] [cyan]{report['embed_model']}[/cyan]  |  "
            f"[bold]Collection:[/bold] {report['collection']}\n"
            f"[bold]Hit@1 (Timestamp):[/bold]   [green]{h1:.2%}[/green]  ({report['n_retrieval']} retrieval queries)\n"
            f"[bold]Hit@{k} (Timestamp):[/bold]   [green]{hk:.2%}[/green]\n"
            f"[bold]Video Hit@{k}:[/bold]         {vh:.2%}   |   [bold]MRR:[/bold] {mrr:.4f}\n"
            f"[bold]Refusal Rate:[/bold]        [green]{ref:.2%}[/green]  ({report['n_refusal']} traps; "
            f"Guard 1 blocked {report.get('guard1_blocks', 0)}/{report['n_refusal']})\n"
            f"[bold]Avg search latency:[/bold]  {report.get('avg_search_ms', 0):.1f} ms   |   "
            f"[bold]Total eval time:[/bold] {elapsed:.1f}s\n"
            f"[dim]Distances — On-topic top-1: {on_lo:.3f}..{on_hi:.3f} (false refusals: {report.get('false_refusal_count', 0)}) | "
            f"Off-topic min: {off_lo:.3f}..{off_hi:.3f} | MAX_DISTANCE={report['max_distance']}[/dim]",
            title="Step 7: Golden Set Evaluation",
        )
    )

    if report["top1_misses"] and verbose:
        console.print(f"\n[yellow]{len(report['top1_misses'])} Hit@1 miss(es):[/yellow]")
        for m in report["top1_misses"]:
            top = m["got"][0] if m["got"] else {}
            console.print(
                f"  • {m['q'][:60]}\n"
                f"    expected {m['expected']} @ {format_timestamp(m['expect_around_sec'] or 0)} | "
                f"Hit@{k} rank={m['rank']} | #1 got {top.get('video_id')} @ {top.get('timestamp')} "
                f"(d={top.get('distance')}) {str(top.get('title',''))[:35]}"
            )

    if report["misses"]:
        console.print(f"\n[bold red]{len(report['misses'])} Hit@{k} / Refusal miss(es):[/bold red]")
        for m in report["misses"]:
            console.print(f"  • [{m['kind']}] {m['q']}")
            if m["kind"] == "retrieval":
                console.print(
                    f"    expected {m['expected']} @ {format_timestamp(m['expect_around_sec'] or 0)} "
                    f"(video_hit={m['video_hit']})"
                )
                if verbose:
                    for g in m["got"]:
                        console.print(
                            f"      got {g['video_id']} @ {g['timestamp']} (d={g['distance']}) {g['title'][:38]}"
                        )
            else:
                console.print(
                    f"    min_dist={m['min_distance']} | expected refusal, got: {m['answer'][:110]}"
                )
    else:
        console.print("\n[bold green]Zero Hit@5 or Refusal misses![/bold green]")


@app.command()
def clean_audio():
    """Delete any leftover audio files in data/audio/."""
    count = 0
    for path in config.AUDIO_DIR.glob("*"):
        if path.is_file():
            path.unlink(missing_ok=True)
            count += 1
    console.print(f"Deleted {count} audio file(s) from {config.AUDIO_DIR}.")


@app.command(name="export-vectors")
def export_vectors_cmd(
    dest: Path = typer.Option(None, "--out", help="Defaults to ./index/vectors.npz"),
):
    """Export Qdrant vectors + text to a compressed .npz for quick cloud upload."""
    target = dest or (config.PROJECT_ROOT / "index" / "vectors.npz")
    info = export_vectors(target)
    console.print(f"Exported [bold]{info['count']}[/bold] vectors ({info['mb']:.1f} MB) to {target}")


@app.command()
def load(
    path: Path = typer.Option(None, "--path", help="Defaults to ./index/vectors.npz"),
):
    """Import vectors from .npz into Qdrant without re-embedding."""
    source = path or (config.PROJECT_ROOT / "index" / "vectors.npz")
    if not source.exists():
        console.print(f"[yellow]No .npz file found at {source}.[/yellow]")
        raise typer.Exit(1)
    info = import_vectors(source)
    console.print(f"[bold green]Loaded {info['count']} chunks[/bold green] ({info['model']}).")


@app.command()
def preflight(
    playlist: str = typer.Option(config.PLAYLIST_URL, "--playlist", "-p"),
):
    """Verify every dependency before starting an ingest batch."""
    ok = True

    def check(name: str, fn):
        nonlocal ok
        try:
            detail = fn()
            console.print(f"  [green]pass[/green] {name}" + (f" — {detail}" if detail else ""))
        except Exception as exc:
            ok = False
            console.print(f"  [red]FAIL[/red] {name} — {type(exc).__name__}: {str(exc)[:100]}")

    console.print("[bold]Config & GPU[/bold]")
    check("LLM backend", lambda: f"{config.LLM_BACKEND}")
    check("Qdrant mode", lambda: "cloud" if config.QDRANT_URL else f"local ({config.QDRANT_PATH})")
    check("GPU health", lambda: _gpu_health() or "no nvidia-smi")

    console.print("\n[bold]Vector store[/bold]")
    check("Qdrant reachable", lambda: f"{len(get_client().get_collections().collections)} collection(s)")
    check("Embedder loads", lambda: f"{config.EMBED_MODEL} ({get_embedder().dim}-dim)")
    check("Collection ready", lambda: ensure_collection())

    console.print("\n[bold]Whisper[/bold]")
    from striver_rag.transcribe import get_model

    check("Whisper loads", lambda: type(get_model()).__name__)
    check("run_whisper path", _probe_run_whisper)

    console.print("\n[bold]Network & LLM[/bold]")
    if playlist:
        check("Playlist lists", lambda: f"{len(list_playlist(playlist))} videos")
    check("LLM responds", _probe_llm)

    if ok:
        console.print("\n[bold green]All preflight checks passed![/bold green]")
    else:
        console.print("\n[bold red]Preflight failed — fix issues above first.[/bold red]")
        raise typer.Exit(1)


def _probe_run_whisper() -> str:
    try:
        segs, _ = run_whisper("__no_such_file__.wav", config.WHISPER_LANG)
        list(segs)
    except (NameError, AttributeError, TypeError, ImportError) as exc:
        raise RuntimeError(f"broken code path: {exc}") from exc
    except Exception:
        pass
    return "faster-whisper code path valid"


def _probe_llm() -> str:
    from striver_rag.answer import _chat

    if config.LLM_BACKEND == "none":
        return "disabled (search still works)"
    reply = _chat("Reply with exactly: ok", "ok?")
    return f"{config.LLM_BACKEND}: {reply.strip()[:12]}"


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port"),
    reload: bool = typer.Option(False, "--reload"),
):
    """Run the FastAPI web app (built in Step 8)."""
    import uvicorn

    if not (config.PROJECT_ROOT / "api" / "main.py").exists():
        console.print("[yellow]Web UI not built yet — we'll build it in Step 8![/yellow]")
        raise typer.Exit(1)

    if str(config.PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(config.PROJECT_ROOT))
    if reload:
        os.chdir(config.PROJECT_ROOT)
        uvicorn.run("api.main:app", host=host, port=port, reload=True)
    else:
        from api.main import app as fastapi_app

        uvicorn.run(fastapi_app, host=host, port=port)


if __name__ == "__main__":
    app()
