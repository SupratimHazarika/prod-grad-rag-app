import os
from typing import List, Optional

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# Same model and dimensionality as the vectors already stored in Qdrant.
# Computed locally with FastEmbed (ONNX) so we do not call Hugging Face Inference.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# Groq retired llama-3.1-8b-instant for free/developer tiers on 2026-08-16.
# Official replacement: openai/gpt-oss-20b (free-tier production model).
DEFAULT_LLM_MODEL = "openai/gpt-oss-20b"
DEFAULT_REASONING_EFFORT = "low"

_embedder = None
_splitter = None


def load_and_chunk_pdf(file_path: str):
    # Imported lazily so /ask does not pay LlamaIndex's import cost on a 512 MB instance.
    from llama_index.readers.file import PDFReader
    from llama_index.core.node_parser import SentenceSplitter

    global _splitter
    if _splitter is None:
        _splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)

    docs = PDFReader().load_data(file_path)
    nodes = _splitter.get_nodes_from_documents(docs)
    return [n.get_content() for n in nodes if n.get_content()]


def _fastembed_cache_dir() -> Optional[str]:
    return os.getenv("FASTEMBED_CACHE_PATH") or None


def _local_files_only() -> bool:
    return os.getenv("FASTEMBED_LOCAL_FILES_ONLY", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def get_embedder():
    """Lazy-load the ONNX MiniLM model once per process."""
    global _embedder
    if _embedder is None:
        from fastembed import TextEmbedding

        kwargs = {"model_name": EMBEDDING_MODEL}
        cache_dir = _fastembed_cache_dir()
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        if _local_files_only():
            kwargs["local_files_only"] = True
        _embedder = TextEmbedding(**kwargs)
    return _embedder


def embed_texts(chunks: List[str]) -> List[List[float]]:
    """Embed texts with local MiniLM. Used for both ingest and query."""
    if not chunks:
        return []
    vectors = []
    for vec in get_embedder().embed(chunks):
        values = vec.tolist() if hasattr(vec, "tolist") else list(vec)
        if len(values) != EMBEDDING_DIM:
            raise ValueError(
                f"Expected {EMBEDDING_DIM}-dim embeddings from {EMBEDDING_MODEL}, "
                f"got {len(values)}"
            )
        vectors.append([float(v) for v in values])
    return vectors


def get_llm_model() -> str:
    return os.getenv("GROQ_MODEL", DEFAULT_LLM_MODEL).strip() or DEFAULT_LLM_MODEL


def _reasoning_effort_for(model: str) -> Optional[str]:
    """GPT-OSS models spend completion tokens on hidden reasoning unless told otherwise."""
    configured = os.getenv("GROQ_REASONING_EFFORT")
    if configured is not None:
        value = configured.strip()
        return value or None
    if model.startswith("openai/gpt-oss"):
        return DEFAULT_REASONING_EFFORT
    return None


_llm_client = None


def get_llm_client() -> OpenAI:
    """Create the Groq client on first use so imports do not require a key."""
    global _llm_client
    if _llm_client is None:
        _llm_client = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
        )
    return _llm_client


def generate_answer(question: str, contexts: List[str]) -> str:
    """Use retrieved PDF chunks as context, then ask the LLM to answer."""
    if not contexts:
        return "I could not find relevant information in the indexed documents."

    context_block = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(contexts))
    # GPT-OSS follows instructions more reliably in the user turn than in a system prompt.
    user = (
        "You are a helpful assistant. Answer ONLY using the provided context. "
        "If the answer is not in the context, say you don't know. Be concise.\n\n"
        f"Context:\n{context_block}\n\nQuestion: {question}\n\nAnswer:"
    )

    model = get_llm_model()
    request = {
        "model": model,
        "messages": [{"role": "user", "content": user}],
        "max_tokens": 400,
        "temperature": 0.2,
    }
    effort = _reasoning_effort_for(model)
    if effort:
        request["reasoning_effort"] = effort
        # Keep the assistant content as the final answer only.
        request["extra_body"] = {"include_reasoning": False}

    try:
        completion = get_llm_client().chat.completions.create(**request)
        return (completion.choices[0].message.content or "").strip()
    except Exception:
        # If Groq is down, still return grounded retrieved text
        joined = "\n\n".join(contexts[:3])
        return (
            "Based on the retrieved documents:\n\n"
            f"{joined}"
        )
