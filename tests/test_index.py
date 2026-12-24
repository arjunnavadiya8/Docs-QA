"""Runs against an in-memory Qdrant with fake embeddings."""

import pytest

from app.index import sync
from tests.fakes import make_store, page


def texts(store):
    points, _ = store.client.scroll(store.collection_name, limit=100)
    return sorted(p.payload["page_content"].partition(" | text: ")[2] for p in points)


def test_repeat_run_changes_nothing():
    store, pages = make_store(), [page("u1", "a", "b"), page("u2", "c")]
    assert sync(pages, store) == {"Added": 3, "Deleted": 0, "Unchanged": 0}
    assert sync(pages, store) == {"Added": 0, "Deleted": 0, "Unchanged": 3}
    assert store.embeddings.count == 3 and texts(store) == ["a", "b", "c"]


def test_changed_page_replaces_only_its_old_chunks():
    store = make_store()
    sync([page("u1", "a", "b"), page("u2", "c")], store)
    changes = sync([page("u1", "a", "NEW"), page("u2", "c")], store)
    assert changes == {"Added": 1, "Deleted": 1, "Unchanged": 2}
    assert store.embeddings.count == 4 and texts(store) == ["NEW", "a", "c"]


def test_removed_page_is_deleted():
    store = make_store()
    sync([page("u1", "a"), page("u2", "c")], store)
    sync([page("u1", "a")], store)
    assert texts(store) == ["a"]


def test_failed_embedding_keeps_the_old_index():
    store = make_store()
    sync([page("u1", "a")], store)
    store.embeddings.error = RuntimeError("wrong key")
    with pytest.raises(RuntimeError):
        sync([page("u1", "b")], store)
    assert texts(store) == ["a"]
