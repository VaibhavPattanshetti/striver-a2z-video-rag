"""Core data structures passed between pipeline steps."""

import uuid
from dataclasses import dataclass

from striver_rag.config import LINK_REWIND_SECONDS
from striver_rag.topics import classify_topic

# Fixed namespace so the same chunk_id ("video_id:start_sec") always hashes
# to the exact same UUID for Qdrant upserts (prevents duplicates on re-run).
_NAMESPACE = uuid.UUID("6f9619ff-8b86-d011-b42d-00c04fc964ff")


def format_timestamp(seconds: int | float) -> str:
    """735 -> '12:15', 4335 -> '1:12:15'."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


@dataclass
class Video:
    video_id: str
    title: str
    duration: int = 0  # seconds

    @property
    def url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.video_id}"


@dataclass
class Segment:
    """One spoken line/utterance with start and end timestamps (in seconds)."""

    start: float
    end: float
    text: str

    @property
    def word_count(self) -> int:
        return len(self.text.split())


@dataclass
class Chunk:
    """One searchable ~75s video moment with its exact timestamp and text."""

    chunk_id: str  # f"{video_id}:{start_sec}"
    video_id: str
    video_title: str
    start_sec: int
    end_sec: int
    text: str
    topic: str = ""

    @property
    def point_id(self) -> str:
        return str(uuid.uuid5(_NAMESPACE, self.chunk_id))

    @property
    def link_sec(self) -> int:
        """Jump 5 seconds early so the viewer catches the start of the explanation."""
        return max(0, self.start_sec - LINK_REWIND_SECONDS)

    @property
    def url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.video_id}&t={self.link_sec}s"

    @property
    def timestamp(self) -> str:
        return format_timestamp(self.link_sec)

    def to_payload(self) -> dict:
        """Flat JSON-safe dictionary stored alongside the vector in Qdrant."""
        return {
            "chunk_id": self.chunk_id,
            "video_id": self.video_id,
            "video_title": self.video_title,
            "start_sec": self.start_sec,
            "end_sec": self.end_sec,
            "text": self.text,
            "topic": self.topic or classify_topic(self.video_title, self.video_id),
        }

    @classmethod
    def from_payload(cls, payload: dict) -> "Chunk":
        vid = payload["video_id"]
        title = payload["video_title"]
        return cls(
            chunk_id=payload["chunk_id"],
            video_id=vid,
            video_title=title,
            start_sec=int(payload["start_sec"]),
            end_sec=int(payload["end_sec"]),
            text=payload["text"],
            topic=payload.get("topic") or classify_topic(title, vid),
        )
