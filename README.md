[README.md](https://github.com/user-attachments/files/35813896/README.md)
# Prod-Grade RAG App

A production-style **Retrieval-Augmented Generation (RAG)** backend in Python. Upload PDFs, index them into a vector database, and ask questions in plain English. Answers are grounded **only** in your documents and come back with their sources.

Built with **FastAPI**, **Qdrant**, **LlamaIndex**, **FastEmbed** (`all-MiniLM-L6-v2`), **Groq (`openai/gpt-oss-20b`)** and **Inngest** for durable, step-based workflows. Dockerized and ready to deploy (e.g. Render).

---

## Features

- **PDF ingestion**: parses PDFs and splits them into overlapping chunks (1000 chars, 200 overlap) with LlamaIndex.
- **Semantic search**: embeds chunks locally with FastEmbed `sentence-transformers/all-MiniLM-L6-v2` (384-dim) and stores them in Qdrant using cosine similarity.
- **Grounded answers**: retrieves the top-k chunks and asks `openai/gpt-oss-20b` on Groq to answer *only* from that context; says "I don't know" otherwise.
- **Source attribution**: every answer returns the source documents it used.
- **Graceful fallback**: if the LLM is unavailable, the API still returns the most relevant retrieved passages.
- **Durable workflows**: ingest and query pipelines run as Inngest functions with retriable steps (`load-and-chunk` → `embed-and-upsert`, `embed-and-search` → `generate-answer`).
- **Idempotent upserts**: deterministic UUIDv5 chunk IDs, so re-ingesting the same file doesn't create duplicates.
- **Production touches**: health check, request validation with Pydantic, configurable CORS, local or cloud Qdrant, Docker image, env-based config.

## Architecture

```mermaid
flowchart LR
    PDF[PDF file] --> L[Load & chunk<br/>LlamaIndex]
    L --> E[Embed<br/>FastEmbed MiniLM-L6-v2]
    E --> Q[(Qdrant<br/>vector DB)]
    U[User question] --> A[FastAPI /ask]
    A --> E2[Embed question]
    E2 --> Q
    Q -->|top-k chunks| G[Groq LLM<br/>GPT-OSS 20B]
    G --> R[Answer + sources]
```

## Tech stack

| Layer | Tool |
|---|---|
| API | FastAPI, Uvicorn, Pydantic |
| Parsing & chunking | LlamaIndex (`PDFReader`, `SentenceSplitter`) |
| Embeddings | FastEmbed ONNX (`all-MiniLM-L6-v2`, local, 384-dim) |
| Vector store | Qdrant (local Docker or Qdrant Cloud) |
| LLM | Groq, `openai/gpt-oss-20b` (OpenAI-compatible client) |
| Workflows | Inngest |
| Packaging | uv, Docker, Python 3.11 |

## Project structure

```
├── main.py              # FastAPI app, /ask + /health, Inngest functions
├── data_loader.py       # PDF loading, chunking, embeddings, LLM answer generation
├── vector_db.py         # Qdrant storage wrapper (create, upsert, search, delete, count)
├── custom_types.py      # Pydantic models for pipeline inputs/outputs
├── scripts/
│   └── ingest_pdf.py    # One-shot CLI to ingest a PDF into Qdrant
├── tests/               # Embedding dimension and Groq model selection tests
├── Dockerfile
├── pyproject.toml / uv.lock
└── .env.example
```

## Getting started

### 1. Prerequisites
- Python 3.11+ and [uv](https://docs.astral.sh/uv/)
- Docker (for local Qdrant)
- A Groq API key

### 2. Install
```bash
git clone https://github.com/SupratimHazarika/prod-grad-rag-app.git
cd prod-grad-rag-app
uv sync
cp .env.example .env   # then fill in GROQ_API_KEY
```

The first local embedding call downloads the MiniLM ONNX model (~90 MB) into the FastEmbed cache.

### 3. Start Qdrant
```bash
docker run -p 6333:6333 qdrant/qdrant
```

### 4. Ingest a PDF
```bash
uv run python scripts/ingest_pdf.py /path/to/document.pdf
```

### 5. Run the API
```bash
uv run uvicorn main:app --reload
```

### 6. Ask a question
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the key points in this document?", "top_k": 5}'
```

Example response:
```json
{
  "answer": "…",
  "sources": ["document.pdf"],
  "num_contexts": 5
}
```

### 7. Tests
```bash
uv sync --group dev
uv run pytest
```

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `POST` | `/ask` | Body: `{ "question": str, "top_k": 1–20 (default 5) }` → `{ answer, sources, num_contexts }` |

Inngest events (when enabled): `rag/ingest_pdf` with `{ pdf_path, source_id? }` and `rag/query` with `{ question, top_k? }`.

## Configuration

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Groq key for LLM answers |
| `GROQ_MODEL` | Groq chat model (default `openai/gpt-oss-20b`) |
| `GROQ_REASONING_EFFORT` | GPT-OSS reasoning budget: `low` (default), `medium`, or `high` |
| `QDRANT_URL` | Qdrant URL (default `http://localhost:6333`) |
| `QDRANT_API_KEY` | Needed for Qdrant Cloud |
| `FASTEMBED_CACHE_PATH` | Directory for the local ONNX embedding model |
| `FASTEMBED_LOCAL_FILES_ONLY` | Set to `1` to load the cached model without downloading (Docker default) |
| `CORS_ORIGINS` | Comma-separated browser origins allowed to call `/ask` |
| `INNGEST_DEV` | `1` for local Inngest dev server, `0` in production |
| `INNGEST_SIGNING_KEY` | Enables Inngest Cloud in production |

`HF_TOKEN` is no longer required. Embeddings run locally and do not call the Hugging Face Inference API.

## Deployment

```bash
docker build -t rag-app .
docker run -p 8000:8000 --env-file .env rag-app
```

The image respects `$PORT`, so it runs as-is on Render and similar hosts. The Docker build pre-downloads the MiniLM ONNX model into `/app/.cache/fastembed`. Point `QDRANT_URL` at Qdrant Cloud and ingest documents with `scripts/ingest_pdf.py`.

Existing Qdrant collections stay compatible: same collection name (`docs`), same model, 384 dimensions, and cosine distance. No re-ingest is required.

## Design notes

- Started on OpenAI embeddings (`text-embedding-3-large`); switched to MiniLM for a free, lightweight 384-dim setup.
- Hugging Face Inference embeddings were replaced with local FastEmbed after free inference credits ran out. Query and ingest share `embed_texts()`.
- Moved answer generation from Hugging Face chat to Groq. After Groq retired Llama 3.1 8B Instant on the free tier, the default model is `openai/gpt-oss-20b` with `reasoning_effort=low`.
- Inngest is only mounted in dev or when a signing key is present, so a simple deploy needs just `/ask`.

## Roadmap

- PDF upload endpoint and a small web UI
- Batch embeddings and async ingestion
- Re-ranking and hybrid (keyword + vector) search
- Evaluation set for answer quality and retrieval accuracy

## Author

**Supratim Hazarika**, Software Engineer · [GitHub](https://github.com/SupratimHazarika)
