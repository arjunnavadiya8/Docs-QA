"""Runs against a real Qdrant with fake embeddings; skipped if it is not running."""

import uuid

import httpx
import pytest

from app.config import settings
from app.gemini import ModelError
from app.index import sync
from app.store import Store, StoreError


@pytest.fixture
def store():
    try:
        httpx.get(f"{settings.qdrant_url}/readyz", timeout=2).raise_for_status()
    except httpx.HTTPError:
        pytest.skip("Qdrant is not running")
    store = Store(f"test_{uuid.uuid4().hex}")
    yield store
    store.drop()


class Embedder:
    def __init__(self):
        self.count = 0

    def __call__(self, documents):
        self.count += len(documents)
        return [[1.0] + [0.0] * (settings.embedding_dimensions - 1) for _ in documents]


def page(url, *sections):
    return {
        "url": url, "title": "T", "last_modified": None,
        "blocks": [
            {"type": "text", "text": t, "heading_path": [f"S{i}"], "anchor": f"s{i}"}
            for i, t in enumerate(sections)
        ],
    }  # fmt: skip


def texts(store):
    return sorted(p["text"] for p in store.payloads().values())


def test_repeat_run_changes_nothing(store):
    embed, pages = Embedder(), [page("u1", "a", "b"), page("u2", "c")]
    assert sync(pages, store, embed).added == 3
    again = sync(pages, store, embed)
    assert (again.added, again.deleted, again.unchanged) == (0, 0, 3)
    assert embed.count == 3 and texts(store) == ["a", "b", "c"]


def test_changed_page_replaces_only_its_old_chunks(store):
    embed = Embedder()
    sync([page("u1", "a", "b"), page("u2", "c")], store, embed)
    changes = sync([page("u1", "a", "NEW"), page("u2", "c")], store, embed)
    assert (changes.added, changes.deleted) == (1, 1)
    assert embed.count == 4 and texts(store) == ["NEW", "a", "c"]


def test_removed_page_is_deleted(store):
    sync([page("u1", "a"), page("u2", "c")], store, Embedder())
    sync([page("u1", "a")], store, Embedder())
    assert texts(store) == ["a"]


def test_changed_details_do_not_reembed(store):
    embed = Embedder()
    sync([page("u1", "a")], store, embed)
    changes = sync([page("u1", "a") | {"last_modified": "today"}], store, embed)
    assert changes.updated == 1 and embed.count == 1
    assert [p["last_modified"] for p in store.payloads().values()] == ["today"]


def test_failed_embedding_keeps_the_old_index(store):
    sync([page("u1", "a")], store, Embedder())

    def broken(documents):
        raise ModelError("down")

    with pytest.raises(ModelError):
        sync([page("u1", "b")], store, broken)
    assert texts(store) == ["a"]


def test_search_on_an_empty_collection_says_so(store):
    store.ensure_collection()
    with pytest.raises(StoreError) as caught:
        store.search([1.0] + [0.0] * (settings.embedding_dimensions - 1), 3)
    assert caught.value.kind == "not_indexed"
