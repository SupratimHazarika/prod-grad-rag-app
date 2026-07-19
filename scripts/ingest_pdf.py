"""
One-shot ingest for production/cloud Qdrant.
Usage:
  uv run python scripts/ingest_pdf.py /path/to/resume.pdf
"""
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from data_loader import load_and_chunk_pdf, embed_texts, EMBEDDING_DIM
from vector_db import QdrantStorage


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/ingest_pdf.py /path/to/file.pdf")
        sys.exit(1)

    pdf_path = Path(sys.argv[1]).expanduser().resolve()
    if not pdf_path.exists():
        print(f"File not found: {pdf_path}")
        sys.exit(1)

    source_id = pdf_path.name
    chunks = load_and_chunk_pdf(str(pdf_path))
    print(f"Loaded {len(chunks)} chunks from {source_id}")

    vecs = embed_texts(chunks)
    ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}-{i}")) for i in range(len(chunks))]
    payloads = [{"source": source_id, "text": chunks[i]} for i in range(len(chunks))]

    store = QdrantStorage(dim=EMBEDDING_DIM)
    store.upsert(ids, vecs, payloads)
    print(f"Upserted. Collection count: {store.count()}")
    store.close()


if __name__ == "__main__":
    main()
