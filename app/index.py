"""Command line: python -m app.index

Compares the chunks we want with the chunks already stored, then changes only
what differs. Running it twice therefore does nothing the second time.
"""

import json
import sys
from collections.abc import Callable
from dataclasses import dataclass

from app.chunker import chunk_page
from app.config import settings
from app.gemini import ModelError, embed_documents
from app.store import Store, StoreError

Embedder = Callable[[list[tuple[str, str]]], list[list[float]]]


@dataclass
class Changes:
    added: int = 0
    updated: int = 0
    deleted: int = 0
    unchanged: int = 0


def sync(pages: list[dict], store: Store, embed: Embedder = embed_documents) -> Changes:
    store.ensure_collection()
    stored = store.payloads()
    changes = Changes()
    wanted_ids: set[str] = set()
    for page in pages:
        new = []
        for chunk in chunk_page(page):
            chunk_id = chunk["id"]
            # Stored with the chunk, so changing the model re-embeds everything.
            chunk["embedding"] = f"{settings.embedding_model}/{settings.embedding_dimensions}"
            wanted_ids.add(chunk_id)
            old = stored.get(chunk_id)
            if old == chunk:
                changes.unchanged += 1
            elif old and old.get("embedding") == chunk["embedding"]:
                store.replace_payload(chunk_id, chunk)  # Same text, new details.
                changes.updated += 1
            else:
                new.append(chunk)
        if new:
            headings = [" > ".join(filter(None, [c["title"], c["section"]])) for c in new]
            vectors = embed([(h, c["text"]) for h, c in zip(headings, new, strict=True)])
            store.upsert(
                [
                    {
                        "id": chunk["id"],
                        "vector": {"dense": vector},
                        "payload": chunk,
                    }
                    for chunk, vector in zip(new, vectors, strict=True)
                ]
            )
            changes.added += len(new)
    # Old chunks go last: if embedding fails above, the previous index still works.
    stale = [chunk_id for chunk_id in stored if chunk_id not in wanted_ids]
    if stale:
        store.delete(stale)
        changes.deleted = len(stale)
    return changes


def load_pages() -> list[dict]:
    files = sorted((settings.data_dir / "pages").glob("*.json"))
    return [json.loads(file.read_text(encoding="utf-8")) for file in files]


def main() -> int:
    pages = load_pages()
    if not pages:
        print("No cleaned pages found. Run: python -m app.scrape", file=sys.stderr)
        return 1
    try:
        store = Store()
        changes = sync(pages, store)
        total = len(store.payloads())
    except (StoreError, ModelError) as exc:
        print(f"Indexing failed: {exc}", file=sys.stderr)
        return 1
    print(
        f"Pages: {len(pages)}  Added: {changes.added}  Updated: {changes.updated}  "
        f"Deleted: {changes.deleted}  Unchanged: {changes.unchanged}  Total stored: {total}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
