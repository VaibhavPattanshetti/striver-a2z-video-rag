"""Step 1 verification script: checks Python packages, GPU/CUDA, and .env keys."""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

console = Console()


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    load_dotenv(project_root / ".env")

    console.print(f"[bold]Python:[/bold] {sys.version.split()[0]}")
    console.print(f"[bold]Project:[/bold] {project_root}\n")

    table = Table(title="Step 1: Environment & Hardware Check")
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Details")

    packages = [
        ("yt-dlp", "yt_dlp"),
        ("faster-whisper", "faster_whisper"),
        ("sentence-transformers", "sentence_transformers"),
        ("qdrant-client", "qdrant_client"),
        ("fastapi", "fastapi"),
        ("typer + rich", "typer"),
        ("google-genai", "google.genai"),
        ("groq", "groq"),
    ]
    for label, mod in packages:
        try:
            __import__(mod)
            table.add_row(label, "[green]OK[/green]", "installed")
        except Exception as exc:
            table.add_row(label, "[red]FAIL[/red]", str(exc))

    try:
        import ctranslate2

        cuda_count = ctranslate2.get_cuda_device_count()
        if cuda_count > 0:
            table.add_row(
                "Whisper GPU (ctranslate2)",
                "[green]CUDA READY[/green]",
                f"{cuda_count} GPU(s) detected",
            )
        else:
            table.add_row(
                "Whisper GPU (ctranslate2)",
                "[yellow]CPU ONLY[/yellow]",
                "0 CUDA devices found by ctranslate2",
            )
    except Exception as exc:
        table.add_row("Whisper GPU (ctranslate2)", "[red]ERROR[/red]", str(exc))

    gemini_set = bool(os.getenv("GEMINI_API_KEY", "").strip())
    groq_set = bool(os.getenv("GROQ_API_KEY", "").strip())
    if gemini_set or groq_set:
        which = ", ".join(
            name for name, ok in [("GEMINI", gemini_set), ("GROQ", groq_set)] if ok
        )
        table.add_row("LLM API Key (.env)", "[green]SET[/green]", which)
    else:
        table.add_row(
            "LLM API Key (.env)",
            "[yellow]PENDING[/yellow]",
            "Empty for now (needed in Step 5)",
        )

    console.print(table)


if __name__ == "__main__":
    main()
