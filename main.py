"""Convenience entrypoint so `uv run main.py ...` works like `striver-rag ...`."""

from striver_rag.cli import app

if __name__ == "__main__":
    app()
