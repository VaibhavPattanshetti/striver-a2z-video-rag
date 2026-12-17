"""Audio -> timestamped Segment[], cached atomically to JSON."""

import json
import os
import sys
import time
from pathlib import Path

from striver_rag.config import (
    TRANSCRIPT_DIR,
    WHISPER_BATCH,
    WHISPER_BEAM,
    WHISPER_COMPUTE,
    WHISPER_DEVICE,
    WHISPER_LANG,
    WHISPER_MODEL,
)
from striver_rag.models import Segment, Video
from striver_rag.playlist import delete_audio, download_audio

_MODEL_CACHE: dict[tuple, object] = {}
_CUDA_DLLS_REGISTERED = False


def _register_cuda_dlls() -> None:
    """Make pip-installed nvidia-cublas/cudnn DLLs discoverable on Windows."""
    global _CUDA_DLLS_REGISTERED
    if _CUDA_DLLS_REGISTERED or os.name != "nt":
        return
    _CUDA_DLLS_REGISTERED = True

    site_packages = Path(sys.prefix) / "Lib" / "site-packages"
    for rel in ("nvidia/cublas/bin", "nvidia/cudnn/bin", "nvidia/cuda_nvrtc/bin"):
        dll_dir = site_packages / rel
        if dll_dir.is_dir():
            os.add_dll_directory(str(dll_dir))
            os.environ["PATH"] = f"{dll_dir}{os.pathsep}{os.environ.get('PATH', '')}"


def _resolve_device() -> tuple[str, str]:
    _register_cuda_dlls()
    device = WHISPER_DEVICE
    if device == "auto":
        try:
            import ctranslate2

            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:
            device = "cpu"

    # int8_float16 fits large-v3 comfortably inside 6GB VRAM while keeping CUDA speed.
    compute = WHISPER_COMPUTE or ("float16" if device == "cuda" else "int8")
    return device, compute


def get_model(model_name: str = WHISPER_MODEL):
    from faster_whisper import WhisperModel

    device, compute = _resolve_device()
    key = (model_name, device, compute)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    try:
        model = WhisperModel(model_name, device=device, compute_type=compute)
    except Exception as exc:
        if device == "cpu":
            raise
        print(f"[transcribe] CUDA failed ({exc}); falling back to CPU int8.")
        device, compute = "cpu", "int8"
        key = (model_name, device, compute)
        model = WhisperModel(model_name, device=device, compute_type=compute)

    _MODEL_CACHE[key] = model
    return model


def get_batched_model(model_name: str = WHISPER_MODEL):
    from faster_whisper import BatchedInferencePipeline

    model = get_model(model_name)
    key = ("batched", id(model))
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = BatchedInferencePipeline(model=model)
    return _MODEL_CACHE[key]


def run_whisper(
    audio_path: str,
    language: str = WHISPER_LANG,
    model_name: str = WHISPER_MODEL,
    vad_filter: bool = True,
):
    """Run faster-whisper with VAD filtering to suppress silence hallucinations."""
    if WHISPER_BATCH > 0:
        try:
            return get_batched_model(model_name).transcribe(
                audio_path,
                language=language,
                beam_size=WHISPER_BEAM,
                batch_size=WHISPER_BATCH,
                vad_filter=vad_filter,
            )
        except (ImportError, AttributeError, TypeError) as exc:
            print(f"[transcribe] batched pipeline unavailable ({exc}); using sequential.")

    return get_model(model_name).transcribe(
        audio_path,
        language=language,
        beam_size=WHISPER_BEAM,
        condition_on_previous_text=False,
        vad_filter=vad_filter,
    )


def transcript_path(video_id: str, directory: Path | None = None) -> Path:
    return (directory or TRANSCRIPT_DIR) / f"{video_id}.json"


def load_transcript(video_id: str, directory: Path | None = None) -> dict | None:
    path = transcript_path(video_id, directory)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(data, dict) or "segments" not in data:
        return None
    return data


def segments_from_transcript(data: dict) -> list[Segment]:
    return [
        Segment(start=float(s["start"]), end=float(s["end"]), text=s["text"])
        for s in data.get("segments", [])
    ]


def write_transcript(
    video: Video,
    segments: list[Segment],
    source: str,
    language: str,
    model_name: str,
    elapsed_seconds: float | None = None,
    directory: Path | None = None,
) -> Path:
    """Atomic write (temp file + os.replace) so Ctrl-C never leaves a corrupt cache."""
    payload = {
        "video_id": video.video_id,
        "title": video.title,
        "source": source,
        "language": language,
        "model": model_name,
        "duration": video.duration,
        "transcribe_seconds": round(elapsed_seconds, 2) if elapsed_seconds is not None else None,
        "segments": [{"start": s.start, "end": s.end, "text": s.text} for s in segments],
    }
    final = transcript_path(video.video_id, directory)
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, final)
    return final


def transcribe_with_whisper(
    video: Video,
    force: bool = False,
    language: str = WHISPER_LANG,
    model_name: str = WHISPER_MODEL,
    keep_audio: bool = False,
) -> tuple[list[Segment], dict]:
    """Transcribe one video with faster-whisper and return (segments, timing_info)."""
    if not force:
        cached = load_transcript(video.video_id)
        if cached is not None and cached.get("source") == "whisper":
            return segments_from_transcript(cached), {
                "cached": True,
                "elapsed_sec": cached.get("transcribe_seconds") or 0.0,
                "duration_sec": cached.get("duration") or video.duration,
            }

    t_dl_start = time.perf_counter()
    audio_path = download_audio(video, force=force)
    dl_sec = time.perf_counter() - t_dl_start

    t_start = time.perf_counter()
    raw_segments, info = run_whisper(str(audio_path), language=language, model_name=model_name)
    segments = [
        Segment(start=float(s.start), end=float(s.end), text=s.text.strip())
        for s in raw_segments
        if s.text and s.text.strip()
    ]

    if not video.duration and getattr(info, "duration", None):
        video.duration = int(info.duration)

    # Guard against overly aggressive VAD dropping quiet mic recordings.
    last_end = segments[-1].end if segments else 0.0
    if video.duration > 120 and last_end < video.duration * 0.3:
        raw_segments, _ = run_whisper(
            str(audio_path), language=language, model_name=model_name, vad_filter=False
        )
        segments = [
            Segment(start=float(s.start), end=float(s.end), text=s.text.strip())
            for s in raw_segments
            if s.text and s.text.strip()
        ]
    whisper_sec = time.perf_counter() - t_start

    write_transcript(
        video=video,
        segments=segments,
        source="whisper",
        language=language,
        model_name=model_name,
        elapsed_seconds=whisper_sec,
    )

    if not keep_audio:
        delete_audio(video.video_id)

    return segments, {
        "cached": False,
        "download_sec": dl_sec,
        "elapsed_sec": whisper_sec,
        "duration_sec": video.duration,
    }
