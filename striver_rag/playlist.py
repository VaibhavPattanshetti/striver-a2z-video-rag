"""Fetch playlist videos, YouTube captions, and audio via yt-dlp."""

import json
import re
import shutil
from pathlib import Path

import yt_dlp

from striver_rag.config import (
    AUDIO_DIR,
    COMPARE_DIR,
    COOKIES_FILE,
    COOKIES_FROM_BROWSER,
    DOWNLOAD_SLEEP_MAX,
    DOWNLOAD_SLEEP_MIN,
)
from striver_rag.models import Segment, Video
from striver_rag.util import with_retry

_BOT_MARKERS = ("not a bot", "sign in to confirm", "too many requests", "http error 429")
_QUIET = {"quiet": True, "no_warnings": True, "noprogress": True}


def _is_bot_challenge(exc: Exception) -> bool:
    return any(marker in str(exc).lower() for marker in _BOT_MARKERS)


def _cookie_opts() -> dict:
    opts: dict = {}
    if COOKIES_FILE:
        opts["cookiefile"] = COOKIES_FILE
    elif COOKIES_FROM_BROWSER:
        opts["cookiesfrombrowser"] = (COOKIES_FROM_BROWSER,)
    if shutil.which("node"):
        opts["js_runtimes"] = {"node": {}}
        opts["remote_components"] = ["ejs:github"]
    return opts


def list_playlist(playlist_url: str) -> list[Video]:
    """List every video in a playlist in a single request using extract_flat."""
    opts = {**_QUIET, "extract_flat": "in_playlist", "skip_download": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(playlist_url, download=False)

    entries = info.get("entries") or [info]
    videos: list[Video] = []
    for e in entries:
        if not e or not e.get("id"):
            continue
        title = e.get("title") or e["id"]
        # Skip deleted/private placeholder entries if YouTube includes any
        if title in ("[Private video]", "[Deleted video]"):
            continue
        videos.append(
            Video(
                video_id=e["id"],
                title=title,
                duration=int(e.get("duration") or 0),
            )
        )
    return videos


def find_audio(video_id: str) -> Path | None:
    """Return an already-downloaded audio file for this video, if any."""
    for path in sorted(AUDIO_DIR.glob(f"{video_id}.*")):
        if path.suffix not in {".part", ".ytdl", ".tmp"}:
            return path
    return None


def download_audio(video: Video, force: bool = False) -> Path:
    """Download raw audio (m4a/webm) to data/audio/<video_id>.<ext>."""
    existing = find_audio(video.video_id)
    if existing and not force:
        return existing

    opts = {
        **_QUIET,
        "format": (
            "bestaudio[audio_channels<=2][language^=en]/"
            "bestaudio[audio_channels<=2][format_note*=original]/"
            "bestaudio[audio_channels<=2]/"
            "bestaudio[language^=en]/bestaudio/best"
        ),
        "outtmpl": str(AUDIO_DIR / f"{video.video_id}.%(ext)s"),
        "overwrites": True,
        "sleep_interval": DOWNLOAD_SLEEP_MIN,
        "max_sleep_interval": DOWNLOAD_SLEEP_MAX,
    }
    opts.update(_cookie_opts())

    def _download() -> None:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([video.url])

    with_retry(
        _download,
        attempts=6,
        label=f"download {video.video_id}",
        is_rate_limit=_is_bot_challenge,
        rate_limit_delay=600,
    )

    path = find_audio(video.video_id)
    if path is None:
        raise RuntimeError(f"yt-dlp finished but no audio file found for {video.video_id}")
    return path


def delete_audio(video_id: str) -> None:
    """Delete local audio after transcription; transcripts are kept instead."""
    for path in AUDIO_DIR.glob(f"{video_id}.*"):
        path.unlink(missing_ok=True)


def _parse_json3_captions(path: Path) -> list[Segment]:
    """Parse YouTube's json3 subtitle format into clean Segments."""
    data = json.loads(path.read_text(encoding="utf-8"))
    segments: list[Segment] = []
    for ev in data.get("events", []):
        segs = ev.get("segs")
        if not segs:
            continue
        text = "".join(s.get("utf8", "") for s in segs)
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            continue
        start = float(ev.get("tStartMs", 0)) / 1000.0
        dur = float(ev.get("dDurationMs", 0)) / 1000.0
        end = start + max(dur, 1.0)
        segments.append(Segment(start=start, end=end, text=text))
    return segments


def fetch_youtube_captions(
    video: Video,
    langs: tuple[str, ...] = ("en-orig", "en", "en-IN", "en-US", "en-GB"),
    out_dir: Path = COMPARE_DIR,
) -> tuple[list[Segment], str | None]:
    """Try fetching manual or auto-generated YouTube captions via yt-dlp.

    Returns (segments, caption_kind) where caption_kind is e.g. 'en (json3)' or None.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob(f"{video.video_id}.*"):
        stale.unlink(missing_ok=True)

    opts = {
        **_QUIET,
        "skip_download": True,
        "ignore_no_formats_error": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": list(langs),
        "subtitlesformat": "json3",
        "outtmpl": str(out_dir / f"{video.video_id}.%(ext)s"),
    }
    opts.update(_cookie_opts())

    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([video.url])

    files = sorted(out_dir.glob(f"{video.video_id}.*.json3"))
    if not files:
        return [], None

    sub_file = files[0]
    segments = _parse_json3_captions(sub_file)
    return segments, sub_file.name
