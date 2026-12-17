"""Pluggable text embedder: lightweight ONNX (fastembed) by default, SentenceTransformers fallback."""

import contextlib
import io
import os
import re
import sys
from typing import Protocol

from striver_rag.config import EMBED_BATCH, EMBED_MODEL, EMBED_QUERY_PREFIX

_BENIGN = re.compile(
    r"unauthenticated requests to the HF Hub|Loading weights:|^\s*$"
)


@contextlib.contextmanager
def _quiet_load():
    captured = io.StringIO()
    try:
        with contextlib.redirect_stderr(captured):
            yield
    finally:
        for line in captured.getvalue().splitlines():
            if not _BENIGN.search(line):
                print(line, file=sys.stderr)


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedder:
    """Lightweight ONNX Runtime embedder via fastembed (no PyTorch dependency)."""

    def __init__(self, model_name: str = EMBED_MODEL, batch_size: int = EMBED_BATCH):
        from fastembed import TextEmbedding

        self.name = model_name
        self.batch_size = batch_size
        try:
            self.model = TextEmbedding(model_name=model_name, local_files_only=True)
        except Exception:
            self.model = TextEmbedding(model_name=model_name)
        self.dim = int(getattr(self.model, "embedding_size", 0) or len(next(self.model.embed(["dim"]))))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [v.tolist() for v in self.model.embed(texts, batch_size=self.batch_size)]

    def embed_query(self, text: str) -> list[float]:
        return next(self.model.embed([EMBED_QUERY_PREFIX + text])).tolist()


class SentenceTransformerEmbedder:
    """Encodes chunks and search queries into normalized 384-dim vectors."""

    def __init__(self, model_name: str = EMBED_MODEL, batch_size: int = EMBED_BATCH):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.batch_size = batch_size
        with _quiet_load():
            try:
                self.model = SentenceTransformer(model_name, local_files_only=True)
            except Exception:
                self.model = SentenceTransformer(model_name)
        get_dim = getattr(self.model, "get_embedding_dimension", None) or (
            self.model.get_sentence_embedding_dimension
        )
        self.dim = int(get_dim())

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [v.tolist() for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        vector = self.model.encode(
            EMBED_QUERY_PREFIX + text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()


_EMBEDDER: Embedder | None = None


def get_embedder() -> Embedder:
    """Load the embedder once per process and reuse it (ONNX fastembed by default)."""
    global _EMBEDDER
    if _EMBEDDER is None:
        backend = os.getenv("STRIVER_EMBED_BACKEND", "auto").lower()
        if backend == "torch":
            _EMBEDDER = SentenceTransformerEmbedder()
        elif backend == "fastembed":
            _EMBEDDER = FastEmbedder()
        else:
            try:
                _EMBEDDER = FastEmbedder()
            except Exception:
                _EMBEDDER = SentenceTransformerEmbedder()
    return _EMBEDDER
