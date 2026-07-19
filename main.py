import logging
import os
import uuid

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import inngest
import inngest.fast_api
from dotenv import load_dotenv

from data_loader import load_and_chunk_pdf, embed_texts, generate_answer, EMBEDDING_DIM
from vector_db import QdrantStorage
from custom_types import RAGChunkAndSrc, RAGUpsertResult, RAGSearchResult, RAGQueryResult

load_dotenv()

# Inngest Cloud needs INNGEST_SIGNING_KEY. For portfolio hosting we only need /ask,
# so skip mounting Inngest unless we're in local dev or a signing key is provided.
_inngest_signing_key = os.getenv("INNGEST_SIGNING_KEY")
_inngest_dev = os.getenv("INNGEST_DEV", "1") == "1"
_enable_inngest = _inngest_dev or bool(_inngest_signing_key)

inngest_client = inngest.Inngest(
    app_id="rag-app",
    logger=logging.getLogger("uvicorn"),
    is_production=bool(_inngest_signing_key) and not _inngest_dev,
    serializer=inngest.PydanticSerializer(),
)


@inngest_client.create_function(
    fn_id="RAG: Ingets PDF",
    trigger=inngest.TriggerEvent(
        event="rag/ingest_pdf",
    ),
)
async def rag_ingest_pdf(ctx: inngest.Context):
    def _load(ctx: inngest.Context) -> RAGChunkAndSrc:
        pdf_path = ctx.event.data.get("pdf_path")
        source_id = ctx.event.data.get("source_id", pdf_path)
        chunks = load_and_chunk_pdf(pdf_path)
        return RAGChunkAndSrc(chunks=chunks, source_id=source_id)

    def _upsert(chunks_and_src: RAGChunkAndSrc) -> RAGUpsertResult:
        chunks = chunks_and_src.chunks
        source_id = chunks_and_src.source_id
        vecs = embed_texts(chunks)
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}-{i}")) for i in range(len(chunks))]
        payloads = [{"source": source_id, "text": chunks[i]} for i in range(len(chunks))]
        QdrantStorage(dim=EMBEDDING_DIM).upsert(ids, vecs, payloads)
        return RAGUpsertResult(ingested=len(chunks))

    chunks_and_src = await ctx.step.run("load-and-chunk", lambda: _load(ctx), output_type=RAGChunkAndSrc)
    ingested = await ctx.step.run("embed-and-upsert", lambda: _upsert(chunks_and_src), output_type=RAGUpsertResult)

    return ingested.model_dump()


@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(
        event="rag/query",
    ),
)
async def rag_query_pdf(ctx: inngest.Context):
    def _search(ctx: inngest.Context) -> RAGSearchResult:
        question = ctx.event.data.get("question", "")
        top_k = int(ctx.event.data.get("top_k", 5))
        query_vec = embed_texts([question])[0]
        result = QdrantStorage(dim=EMBEDDING_DIM).search(query_vec, top_k=top_k)
        return RAGSearchResult(contexts=result["contexts"], sources=result["sources"])

    def _answer(ctx: inngest.Context, found: RAGSearchResult) -> RAGQueryResult:
        question = ctx.event.data.get("question", "")
        answer = generate_answer(question, found.contexts)
        return RAGQueryResult(
            answer=answer,
            sources=found.sources,
            num_contexts=len(found.contexts),
        )

    found = await ctx.step.run("embed-and-search", lambda: _search(ctx), output_type=RAGSearchResult)
    result = await ctx.step.run("generate-answer", lambda: _answer(ctx, found), output_type=RAGQueryResult)
    return result.model_dump()


app = FastAPI(title="Product Grad RAG App")

# Browser calls only allowed from these origins (set CORS_ORIGINS in .env / host)
_cors_origins = [
    origin.strip().rstrip("/")
    for origin in os.getenv(
        "CORS_ORIGINS",
        "https://startling-tapioca-c436b9.netlify.app",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=RAGQueryResult)
def ask(req: AskRequest):
    """
    Easy HTTP endpoint for asking questions about ingested PDFs.
    Flow: question -> embed -> search Qdrant -> LLM answer from contexts.
    """
    query_vec = embed_texts([req.question])[0]
    found = QdrantStorage(dim=EMBEDDING_DIM).search(query_vec, top_k=req.top_k)
    answer = generate_answer(req.question, found["contexts"])
    return RAGQueryResult(
        answer=answer,
        sources=found["sources"],
        num_contexts=len(found["contexts"]),
    )


if _enable_inngest:
    inngest.fast_api.serve(app, inngest_client, functions=[rag_ingest_pdf, rag_query_pdf])
