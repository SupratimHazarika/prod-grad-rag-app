import math

from data_loader import EMBEDDING_DIM, EMBEDDING_MODEL, embed_texts


def test_embedding_model_matches_existing_qdrant_collection():
    assert EMBEDDING_MODEL == "sentence-transformers/all-MiniLM-L6-v2"
    assert EMBEDDING_DIM == 384


def test_embed_texts_returns_384_dim_vectors():
    vectors = embed_texts(
        [
            "FastAPI retrieval augmented generation",
            "Qdrant cosine similarity search",
        ]
    )
    assert len(vectors) == 2
    for vec in vectors:
        assert len(vec) == 384
        assert all(isinstance(v, float) for v in vec)
        norm = math.sqrt(sum(v * v for v in vec))
        # MiniLM / FastEmbed returns L2-normalized vectors; Qdrant cosine also
        # normalizes on insert, so either way existing collections stay compatible.
        assert 0.99 <= norm <= 1.01


def test_embed_texts_empty_input():
    assert embed_texts([]) == []
