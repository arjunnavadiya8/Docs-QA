from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from app.config import settings


class FakeEmbeddings(Embeddings):
    """Questions have the given similarity to documents, slightly less to each later one."""

    def __init__(self):
        self.count, self.similarity, self.error = 0, 0.8, None

    def embed_documents(self, texts):
        if self.error:
            raise self.error
        self.count += len(texts)
        rest = [0.0] * (settings.embedding_dimensions - 3)
        return [[1.0, 0.0, 0.01 * (self.count + i), *rest] for i in range(len(texts))]

    def embed_query(self, text):
        rest = [0.0] * (settings.embedding_dimensions - 2)
        return [self.similarity, (1 - self.similarity**2) ** 0.5, *rest]


def make_store():
    options = {"validate_embeddings": False, "validate_collection_config": False}
    return QdrantVectorStore(QdrantClient(":memory:"), "test", FakeEmbeddings(), **options)


def page(url, *sections):
    blocks = [
        {"type": "text", "text": text, "heading_path": [f"S{i}"], "anchor": f"s{i}"}
        for i, text in enumerate(sections)
    ]
    return {"url": url, "title": "T", "blocks": blocks}
