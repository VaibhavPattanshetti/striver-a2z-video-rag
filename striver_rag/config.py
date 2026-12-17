"""Central configuration loaded from .env and environment variables."""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# hf_xet can hang indefinitely on Windows during large model downloads; standard HTTPS is reliable.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Runtime data lives inside ./data (gitignored) so you can inspect files easily.
ROOT = Path(os.getenv("STRIVER_ROOT", PROJECT_ROOT / "data"))
AUDIO_DIR = ROOT / "audio"
TRANSCRIPT_DIR = ROOT / "transcripts"
COMPARE_DIR = ROOT / "compare"

for _d in (AUDIO_DIR, TRANSCRIPT_DIR, COMPARE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

PLAYLIST_URL = os.getenv(
    "STRIVER_PLAYLIST_URL",
    "https://www.youtube.com/playlist?list=PLgUwDviBIf0oF6QL8m22w1hIDC1vJ_BHz",
)

# Transcription settings (locked in from RTX 3050 6GB benchmarks)
# - large-v3 + int8_float16 + batch=4: safe while using laptop (~5h for 114.5h)
# - Set STRIVER_WHISPER_BATCH=8 for overnight runs with heavy apps closed (~4.6h, ~5.4GB VRAM)
WHISPER_MODEL = os.getenv("STRIVER_WHISPER_MODEL", "large-v3")
WHISPER_DEVICE = os.getenv("STRIVER_WHISPER_DEVICE", "auto")  # auto | cuda | cpu
WHISPER_COMPUTE = os.getenv("STRIVER_WHISPER_COMPUTE", "int8_float16")
WHISPER_LANG = os.getenv("STRIVER_WHISPER_LANG", "en")
WHISPER_BEAM = int(os.getenv("STRIVER_WHISPER_BEAM", 5))
WHISPER_BATCH = int(os.getenv("STRIVER_WHISPER_BATCH", 4))

# Polite delays between YouTube requests to avoid bot challenges
DOWNLOAD_SLEEP_MIN = float(os.getenv("STRIVER_DOWNLOAD_SLEEP_MIN", 2))
DOWNLOAD_SLEEP_MAX = float(os.getenv("STRIVER_DOWNLOAD_SLEEP_MAX", 6))
COOKIES_FROM_BROWSER = os.getenv("STRIVER_COOKIES_FROM_BROWSER", "")
_raw_cookies = os.getenv("STRIVER_COOKIES_FILE", "").strip()
COOKIES_FILE = (
    str((PROJECT_ROOT / _raw_cookies).resolve())
    if _raw_cookies and not Path(_raw_cookies).is_absolute()
    else _raw_cookies
)

# Chunking settings (time-window based so timestamps are preserved)
CHUNK_SECONDS = int(os.getenv("STRIVER_CHUNK_SECONDS", 75))
CHUNK_OVERLAP_SECONDS = int(os.getenv("STRIVER_CHUNK_OVERLAP", 15))
MIN_CHUNK_WORDS = int(os.getenv("STRIVER_MIN_CHUNK_WORDS", 15))
LINK_REWIND_SECONDS = int(os.getenv("STRIVER_LINK_REWIND", 5))

# Embeddings (BAAI/bge-small-en-v1.5 won our Step 7 benchmark: 90.3% Hit@5 vs 74.2% MiniLM)
EMBED_MODEL = os.getenv("STRIVER_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_BATCH = int(os.getenv("STRIVER_EMBED_BATCH", 16))
EMBED_QUERY_PREFIX = os.getenv(
    "STRIVER_EMBED_QUERY_PREFIX",
    "Represent this sentence for searching relevant passages: ",
)

# Vector store (Qdrant: local folder by default, Qdrant Cloud when QDRANT_URL is set)
QDRANT_URL = os.getenv("QDRANT_URL", "")
QDRANT_PATH = Path(os.getenv("STRIVER_QDRANT_PATH", ROOT / "qdrant"))
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
COLLECTION = os.getenv("STRIVER_COLLECTION", "striver_dsa_bge")
UPSERT_BATCH = int(os.getenv("STRIVER_UPSERT_BATCH", 128))
BUNDLE_VECTORS_PATH = PROJECT_ROOT / "deploy" / "vectors.npz"
BUNDLE_META_PATH = PROJECT_ROOT / "deploy" / "meta.json"
USE_BUNDLE = os.getenv("STRIVER_USE_BUNDLE", "auto")  # auto | 1 | 0

# Retrieval tuning (calibrated for BAAI/bge-small-en-v1.5 on English queries:
# on-topic top-1 sits at 0.09..0.25, off-topic floor sits at 0.30..0.42)
TOP_K = int(os.getenv("STRIVER_TOP_K", 6))
MAX_DISTANCE = float(os.getenv("STRIVER_MAX_DISTANCE", 0.28))
CONFIDENT_DISTANCE = float(os.getenv("STRIVER_CONFIDENT_DISTANCE", 0.22))
TITLE_BOOST = float(os.getenv("STRIVER_TITLE_BOOST", 0.03))

# LLM settings (optional summarization; /search works without any LLM key)
_DEFAULT_BACKEND = (
    "gemini"
    if (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    else ("groq" if os.getenv("GROQ_API_KEY") else "none")
)
LLM_BACKEND = os.getenv("STRIVER_LLM_BACKEND", _DEFAULT_BACKEND)  # gemini | groq | none
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_MODEL = os.getenv("STRIVER_LLM_MODEL", "")  # blank = use backend default
GEMINI_MODEL = os.getenv("STRIVER_GEMINI_MODEL", "gemini-2.0-flash")
GROQ_MODEL = os.getenv("STRIVER_GROQ_MODEL", "openai/gpt-oss-120b")

REFUSAL = "This topic isn't covered in these lectures."

# Web API settings
MAX_QUESTION_CHARS = int(os.getenv("STRIVER_MAX_QUESTION_CHARS", 500))
RATE_LIMIT_REQUESTS = int(os.getenv("STRIVER_RATE_LIMIT_REQUESTS", 20))
RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("STRIVER_RATE_LIMIT_WINDOW", 60))
