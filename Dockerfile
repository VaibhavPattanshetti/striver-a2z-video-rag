FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/app/.fastembed_cache \
    STRIVER_USE_BUNDLE=1 \
    STRIVER_EMBED_BACKEND=fastembed

COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

# Pre-bake BAAI/bge-small-en-v1.5 ONNX weights into the image so cold starts don't hit HuggingFace
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"

COPY striver_rag/ ./striver_rag/
COPY api/ ./api/
COPY deploy/ ./deploy/

EXPOSE 8000

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
