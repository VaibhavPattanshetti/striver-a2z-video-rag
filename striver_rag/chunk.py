"""Segment[] -> Chunk[], merged into overlapping time windows.

Chunking runs in the time domain on the segment list (never splitting a segment),
so every chunk keeps exact start/end timestamps for YouTube jump links.
"""

import re
from collections import Counter

from striver_rag.config import (
    CHUNK_OVERLAP_SECONDS,
    CHUNK_SECONDS,
    MIN_CHUNK_WORDS,
)
from striver_rag.models import Chunk, Segment, Video

_SENTENCE_SPLIT = re.compile(r"[.!?\n]+")


def is_repetitive(text: str, threshold: float = 0.6) -> bool:
    """True if Whisper got stuck repeating the same phrase across the chunk."""
    sentences = [s.strip().lower() for s in _SENTENCE_SPLIT.split(text) if s.strip()]
    if len(sentences) < 3:
        return False
    most_common = Counter(sentences).most_common(1)[0][1]
    return most_common / len(sentences) >= threshold


def chunk_segments(
    video: Video,
    segments: list[Segment],
    window_seconds: int = CHUNK_SECONDS,
    overlap_seconds: int = CHUNK_OVERLAP_SECONDS,
    min_words: int = MIN_CHUNK_WORDS,
) -> list[Chunk]:
    """Group spoken segments into ~75s windows with segment-aligned overlap."""
    segments = [s for s in segments if s.text.strip()]
    if not segments:
        return []

    chunks: list[Chunk] = []
    i = 0
    while i < len(segments):
        window_start = segments[i].start
        j = i
        while j < len(segments) and segments[j].end - window_start < window_seconds:
            j += 1

        last = min(j, len(segments) - 1)
        body_segments = segments[i : last + 1]

        body = " ".join(s.text.strip() for s in body_segments).strip()
        start_sec = int(body_segments[0].start)
        end_sec = int(body_segments[-1].end)

        if len(body.split()) >= min_words and not is_repetitive(body):
            chunks.append(
                Chunk(
                    chunk_id=f"{video.video_id}:{start_sec}",
                    video_id=video.video_id,
                    video_title=video.title,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    text=f"{video.title}\n\n{body}",
                )
            )

        if last >= len(segments) - 1:
            break

        # Step back into the overlap region, aligned to a whole segment boundary.
        # Check `end > overlap_start` so ~28s batched segments still overlap.
        overlap_start = segments[last].end - overlap_seconds
        next_i = last + 1
        for k in range(i, last + 1):
            if segments[k].end > overlap_start:
                next_i = k
                break

        # Always advance at least 1 segment so a very long segment never loops forever.
        i = max(next_i, i + 1)

    return chunks
