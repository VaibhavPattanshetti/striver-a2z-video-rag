"""Step 5 test script: tests grounded LLM answers (English + Hinglish) and refusal guards."""

import time

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from striver_rag import config
from striver_rag.answer import answer

console = Console()


def main() -> None:
    model = config.LLM_MODEL or (
        config.GEMINI_MODEL if config.LLM_BACKEND == "gemini" else config.GROQ_MODEL
    )
    console.print(f"[bold]Active LLM backend:[/bold] [cyan]{config.LLM_BACKEND}[/cyan] ({model})\n")

    tests = [
        ("English DSA question", "Why don't we measure time complexity in seconds?"),
        ("Hinglish DSA question", "worst case time complexity aur space complexity kya hota hai?"),
        ("Off-topic trap (Guard 1)", "How do React hooks like useEffect work?"),
        ("Subtle DSA trap (Guard 2)", "How does Dijkstra's shortest path algorithm work?"),
    ]

    for label, q in tests:
        t0 = time.perf_counter()
        res = answer(q)
        elapsed = time.perf_counter() - t0

        border = "green" if res["grounded"] else "yellow"
        console.print(
            Panel(
                f"[bold]Q:[/bold] {q}\n\n{res['answer']}\n\n"
                f"[dim]grounded={res['grounded']} | retrieved={res['retrieved']} | time={elapsed:.2f}s[/dim]",
                title=label,
                border_style=border,
            )
        )
        if res["citations"]:
            tbl = Table(show_header=True)
            tbl.add_column("#", width=3)
            tbl.add_column("Lecture")
            tbl.add_column("At", width=7)
            tbl.add_column("Jump URL")
            for idx, c in enumerate(res["citations"], start=1):
                tbl.add_row(f"[{idx}]", c["title"][:45], c["timestamp"], c["url"])
            console.print(tbl)
        console.print()


if __name__ == "__main__":
    main()
