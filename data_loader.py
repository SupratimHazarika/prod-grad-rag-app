import os
from typing import List

# from openai import OpenAI
from huggingface_hub import InferenceClient
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter

from dotenv import load_dotenv

load_dotenv()

# --- OpenAI (commented out: quota exceeded) ---
# client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
# EMBEDDING_MODEL = "text-embedding-3-large"
# EMBEDDING_DIM = 3072

# --- Hugging Face Inference ---
client = InferenceClient(api_key=os.getenv("HF_TOKEN"))
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)

def load_and_chunk_pdf(file_path: str):
    docs = PDFReader().load_data(file_path)
    nodes = splitter.get_nodes_from_documents(docs)
    return [n.get_content() for n in nodes if n.get_content()]

def _normalize_embedding(raw) -> List[float]:
    """HF may return a sentence vector or token-level matrix; mean-pool if needed."""
    # InferenceClient often returns a numpy array
    if hasattr(raw, "tolist"):
        raw = raw.tolist()

    if raw is None or (isinstance(raw, list) and len(raw) == 0):
        return []
    if isinstance(raw[0], (int, float)):
        return [float(v) for v in raw]
    # token embeddings -> mean pool
    dim = len(raw[0])
    summed = [0.0] * dim
    for token_vec in raw:
        for i, v in enumerate(token_vec):
            summed[i] += float(v)
    n = float(len(raw))
    return [v / n for v in summed]

def embed_texts(chunks: List[str]):
    # OpenAI version:
    # response = client.embeddings.create(
    #     model=EMBEDDING_MODEL,
    #     input=chunks,
    # )
    # return [r.embedding for r in response.data]

    embeddings = []
    for chunk in chunks:
        raw = client.feature_extraction(chunk, model=EMBEDDING_MODEL)
        embeddings.append(_normalize_embedding(raw))
    return embeddings


# Chat via Groq (stable free tier) — HF chat was too flaky
# HF version (commented out):
# LLM_PROVIDER = "featherless-ai"
# LLM_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
# llm_client = InferenceClient(provider=LLM_PROVIDER, api_key=os.getenv("HF_TOKEN"))

from openai import OpenAI

LLM_MODEL = "llama-3.1-8b-instant"
llm_client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)


def generate_answer(question: str, contexts: List[str]) -> str:
    """Use retrieved PDF chunks as context, then ask the LLM to answer."""
    if not contexts:
        return "I could not find relevant information in the indexed documents."

    context_block = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(contexts))
    system = (
        "You are a helpful assistant. Answer ONLY using the provided context. "
        "If the answer is not in the context, say you don't know. Be concise."
    )
    user = f"Context:\n{context_block}\n\nQuestion: {question}\n\nAnswer:"

    try:
        completion = llm_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=400,
            temperature=0.2,
        )
        return (completion.choices[0].message.content or "").strip()
    except Exception:
        # If Groq is down, still return grounded retrieved text
        joined = "\n\n".join(contexts[:3])
        return (
            "Based on the retrieved documents:\n\n"
            f"{joined}"
        )
