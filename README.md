# Striver's A2Z DSA Sheet — Timestamp-Level Video RAG

Search any DSA concept across **315 lectures (114.5 hours, 6,933 moments)** of Striver's A2Z DSA playlist and jump directly to the moment it was explained — with DSA topic filtering, embedded playback, and grounded AI summaries with 3 citation/refusal guards.

**Live Demo:** [https://striver-a2z-video-rag.onrender.com](https://striver-a2z-video-rag.onrender.com)

> The demo runs on Render's free tier, so the first request after a period of inactivity can take 30–50 seconds to wake up.

*Unofficial student project, not affiliated with Striver or take U forward. All lectures belong to their creator.*

<!-- Add a screenshot: save it as docs/screenshot.png, then move the next line out of this comment
![Search results and embedded player](docs/screenshot.png)
-->

---

## Key Features

- **Timestamp Search (`~25–35 ms`):** Embeds your query with `BAAI/bge-small-en-v1.5` (ONNX `fastembed`) and jumps to the matching lecture moment (with a 5-second rewind buffer).
- **10 DSA Topic Filters:** Filter results cleanly by `Graphs`, `DP`, `Trees & BST`, `Arrays & Sorting`, `Binary Search`, `Linked List`, `Stack & Queue`, `Greedy`, `Sliding Window`, or `Basics & Maths`.
- **Grounded AI Summaries with Citation Guards (3 Layers):**
  1. **Distance Gate (`MAX_DISTANCE=0.28`):** Rejects off-topic queries before calling any LLM.
  2. **Strict Grounding Prompt:** Instructs the LLM to refuse if transcript excerpts don't cover the question.
  3. **Citation Presence Check:** Verifies the response cites at least one retrieved excerpt (`[1]`, `[2]`...) and maps used citations to verified timestamps *(checks citation presence, not sentence-by-sentence entailment)*.
- **Zero-Cost Cloud Ready (`$0`, No Credit Card):** Ships a compressed `9.49 MB` vector bundle (`deploy/vectors.npz`) loaded into in-memory Qdrant (`~306 MB` RAM active, fits inside Render's 512 MB Free Tier).

---

## Evaluation Results (60-Question Golden Set)

Evaluated on `eval/golden.json` (`45` DSA timestamp-retrieval queries + `15` out-of-syllabus refusal traps) using **`BAAI/bge-small-en-v1.5`** (ONNX `fastembed`):

| Metric | Score | Notes |
| :--- | :---: | :--- |
| **Hit@1 (Timestamp Window)** | **`62.22%`** | `28 / 45` retrieval queries |
| **Hit@5 (Timestamp)** | **`91.11%`** | `41 / 45` retrieval queries |
| **Video Hit@5** | **`97.78%`** | `44 / 45` landed in the right lecture |
| **MRR** | **`0.7304`** | Mean Reciprocal Rank across top 5 |
| **Refusal Rate (Calibration Set)** | **`100.00%`** | `15 / 15` traps (`Guard 1`: `12/15`, `Guard 2`: `3/15`; `0` false refusals) |
| **Avg Search Latency (Local)** | **`25.3–35.3 ms`** | Warm ONNX embed + Qdrant query |

> **Notes on Evaluation Methodology:**
> - **What counts as a hit:** The returned chunk is from the expected video and overlaps a tolerance window (typically ±150–180 seconds) around the expected timestamp.
> - **Embedding Model Selection:** In an earlier like-for-like benchmark on the initial retrieval set (`31` queries), `BAAI/bge-small-en-v1.5` outperformed `all-MiniLM-L6-v2` (`90.3%` vs `74.2%` Hit@5), so `all-MiniLM-L6-v2` was dropped before expanding `eval/golden.json` to `60` questions.
> - **Cutoff Calibration:** `MAX_DISTANCE = 0.28` was calibrated using `eval/golden.json` (`15` out-of-syllabus traps), so `100%` refusal reflects calibrated behavior on this benchmark rather than an unseen held-out test set.

---

## Architecture

```text
Offline Ingestion (once, local GPU):
  YouTube Playlist (315 lectures, 114.5h)
    └─ yt-dlp (audio) -> faster-whisper large-v3 -> ~75–90s windows (~15s+ overlap)
    └─ BAAI/bge-small-en-v1.5 (384-dim) + topic tags -> Qdrant -> deploy/vectors.npz (9.49 MB)

Online Serving (FastAPI + Docker, ~306 MB RAM):
  User Query + Optional Topic
    └─ fastembed ONNX (BAAI/bge-small-en-v1.5) -> In-Memory Qdrant (6,933 chunks)
    └─ Top-K Timestamp Results (instant, free)
    └─ Optional "Summarise" -> Guard 1 (cutoff 0.28) -> Groq LLM -> Guard 2 & 3 -> Cited Summary
```

---

## Project Structure

```text
striver-a2z-video-rag/
├── api/
│   ├── main.py               # FastAPI backend (/search, /ask, /meta, /stats, /health)
│   └── static/index.html     # Single-page UI with topic filter & YouTube player
├── deploy/
│   ├── vectors.npz           # Pre-built 6,933 vectors + payloads + topic tags (9.49 MB)
│   └── meta.json             # Lecture count, hours & topic breakdown
├── striver_rag/
│   ├── config.py             # Environment config & retrieval thresholds
│   ├── models.py             # Video, Segment, Chunk dataclasses
│   ├── playlist.py           # yt-dlp playlist fetcher & polite audio downloader
│   ├── transcribe.py         # faster-whisper GPU transcription & transcript caching
│   ├── chunk.py              # Segment-aligned ~75–90s chunker with overlap
│   ├── topics.py             # Rule-based 10-topic classifier with manual overrides
│   ├── embed.py              # ONNX fastembed (default) + SentenceTransformers fallback
│   ├── index.py              # Qdrant search, title boost, .npz export/import & :memory: loader
│   ├── answer.py             # 3-guard grounded Groq/Gemini summarizer
│   ├── evaluate.py           # Golden-set benchmark runner
│   └── cli.py                # Typer CLI (ingest, search, ask, eval, stats)
├── eval/golden.json          # 60 evaluation queries (45 retrieval + 15 refusal traps)
├── Dockerfile                # Slim Linux container (pre-bakes ONNX model, no PyTorch/CUDA)
├── render.yaml               # Render Free Blueprint config
└── requirements-deploy.txt   # Minimal serving dependencies
```

---

## Quickstart (Clone & Run in 60 Seconds)

Requires **Python 3.11 or 3.12**. You **do not need a GPU** or hours of transcription to run this locally — all `6,933` vectors are already included in `deploy/vectors.npz`.

### 1. Clone the repository
```bash
git clone https://github.com/VaibhavPattanshetti/striver-a2z-video-rag.git
cd striver-a2z-video-rag
```

### 2. Install lightweight web dependencies & run
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate

pip install -r requirements-deploy.txt
```

*(Optional)* Create a `.env` file and add a free `GROQ_API_KEY` if you want the **Summarise** button enabled (timestamp search works without any API key):
```bash
# macOS / Linux:
cp .env.example .env
# Windows PowerShell:
Copy-Item .env.example .env
```

Start the web app:
```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** in your browser!

---

## Full Pipeline Setup (Optional — Re-ingest From YouTube)

To transcribe the playlist from scratch, install the full dependencies with `uv`. GPU transcription was tuned for an RTX 3050 6GB on Windows (settings in `striver_rag/config.py`).

```bash
uv sync --extra cuda          # Windows + NVIDIA GPU (use plain `uv sync` for Windows CPU)
```

Add `STRIVER_USE_BUNDLE=0` to your `.env` so new vectors are saved to local Qdrant instead of reading the in-memory bundle. Then run:

```bash
uv run striver-rag ingest     # download, transcribe, chunk and index
uv run striver-rag stats
uv run striver-rag eval
```

`ingest` works in batches (by default up to 60 videos or about 60 minutes). Run it again to resume until the whole playlist is done.
