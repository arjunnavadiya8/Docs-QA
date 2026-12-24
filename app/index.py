"""Command line: python -m app.index

Adds the chunks that are not stored yet and deletes the ones no longer wanted. Running it twice
therefore does nothing the second time.
"""

import json
import sys
import time

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client.models import Distance, VectorParams

from app.chunker import chunk_page
from app.config import settings
from app.rag import ModelError, get_store

BATCH = 50
WAITS = (5, 15, 30, 60)  # Seconds. Gemini's free tier limits requests per minute.


def stored_ids(store: QdrantVectorStore) -> set[str]:
    points, _ = store.client.scroll(store.collection_name, limit=100_000, with_payload=False)
    return {str(point.id) for point in points}


def sync(pages: list[dict], store: QdrantVectorStore) -> dict[str, int]:
    if not store.client.collection_exists(store.collection_name):
        size = VectorParams(size=settings.embedding_dimensions, distance=Distance.COSINE)
        store.client.create_collection(store.collection_name, vectors_config=size)
    stored = stored_ids(store)
    wanted = {chunk.id: chunk for page in pages for chunk in chunk_page(page)}
    new = [chunk for chunk_id, chunk in wanted.items() if chunk_id not in stored]
    for start in range(0, len(new), BATCH):
        _add(new[start : start + BATCH], store)
    # Old chunks go last: if embedding fails above, the previous index still works.
    stale = list(stored - wanted.keys())
    if stale:
        store.delete(stale)
    return {"Added": len(new), "Deleted": len(stale), "Unchanged": len(wanted) - len(new)}


def _add(chunks: list[Document], store: QdrantVectorStore) -> None:
    for wait in (*WAITS, None):
        try:
            store.add_documents(chunks)
            return
        except Exception as exc:
            # Waiting does not fix a wrong key, for example.
            if wait is None or ModelError(exc).kind == "error":
                raise
            time.sleep(wait)


def main() -> int:
    files = sorted((settings.data_dir / "pages").glob("*.json"))
    if not files:
        print("No cleaned pages found. Run: python -m app.scrape", file=sys.stderr)
        return 1
    store = get_store()
    try:
        changes = sync([json.loads(file.read_text(encoding="utf-8")) for file in files], store)
        total = len(stored_ids(store))
    except Exception as exc:
        print(f"Indexing failed: {type(exc).__name__}: {str(exc)[:300]}", file=sys.stderr)
        return 1
    print(f"Pages: {len(files)}", *(f"{k}: {v}" for k, v in changes.items()), f"Total: {total}", sep="  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
