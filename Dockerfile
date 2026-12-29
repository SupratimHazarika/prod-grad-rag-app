FROM python:3.11-slim

WORKDIR /app

# System deps for PDF parsing / native wheels if needed
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock ./
RUN pip install --no-cache-dir uv \
    && uv sync --frozen --no-dev

COPY . .

ENV PATH="/app/.venv/bin:$PATH"
ENV PORT=8000
# Persist the ONNX MiniLM cache in the image so cold starts do not download it.
ENV FASTEMBED_CACHE_PATH=/app/.cache/fastembed
ENV FASTEMBED_LOCAL_FILES_ONLY=1

# Bake the embedding model into the image (public HF download, no token required).
RUN python -c "from fastembed import TextEmbedding; list(TextEmbedding(model_name='sentence-transformers/all-MiniLM-L6-v2', cache_dir='/app/.cache/fastembed').embed(['warmup']))" \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port ${PORT}"]
