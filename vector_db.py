import os
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct


class QdrantStorage:
    def __init__(self, url=None, collection="docs", dim=384, api_key=None):
        url = url or os.getenv("QDRANT_URL", "http://localhost:6333")
        api_key = api_key if api_key is not None else os.getenv("QDRANT_API_KEY")

        # Cloud clusters need an API key; local Docker does not
        if api_key:
            self.client = QdrantClient(url=url, api_key=api_key, timeout=30)
        else:
            self.client = QdrantClient(url=url, timeout=30)

        self.collection = collection

        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )

    def upsert(self, ids, vectors, payloads):
        points = [PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i]) for i in range(len(ids))]
        self.client.upsert(collection_name=self.collection, points=points)

    def search(self, query_vector, top_k=10):
        results = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        ).points
        contexts = []
        sources = set()

        for result in results:
            payload = getattr(result, "payload", None) or {}
            text = payload.get("text", "")
            source = payload.get("source", "")

            if text and source:
                contexts.append(text)
                sources.add(source)

        return {
            "contexts": contexts,
            "sources": list(sources),
        }

    def delete(self, ids):
        self.client.delete(collection_name=self.collection, points_ids=ids)

    def count(self):
        return self.client.count(collection_name=self.collection)

    def close(self):
        self.client.close()
