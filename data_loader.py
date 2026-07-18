from openai import OpenAI
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SemanticSplitter

from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
EMBEDDING_MODEL = "text-embedding-3-large"
EMBEDDING_DIM = 3072

splitter = SemanticSplitter(chunk_size=1000, chunk_overlap=200)

def load_and_chunk_pdf(file_path: str):
    docs = PDFReader().load_data(file_path)
    texts = [d.text for d in docs if getattr(d, "text", None)]
    chunks = []
    for t in texts:
        chunks.extend(splitter.get_chunks(t))
    return chunks

def embed_texts(chunks: List[str]):
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=chunks,
    )
    return [r.embedding for r in response.data]