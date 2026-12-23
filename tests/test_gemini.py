import json

import httpx
import pytest
from pydantic import SecretStr

from app import gemini
from app.config import settings
from eval import run


@pytest.fixture
def requests(monkeypatch):
    """Record calls to a fake embedding service."""
    seen = []

    def handler(request):
        batch = json.loads(request.content)["requests"]
        seen.append([item["content"]["parts"][0]["text"] for item in batch])
        vector = {"values": [1.0] * settings.embedding_dimensions}
        return httpx.Response(200, json={"embeddings": [vector] * len(batch)})

    monkeypatch.setattr(gemini, "client", httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(settings, "gemini_api_key", SecretStr("k"))
    gemini.embed_query.cache_clear()
    yield seen
    gemini.embed_query.cache_clear()


def test_repeated_question_is_embedded_once(requests):
    assert gemini.embed_query("a") == gemini.embed_query("a")
    assert len(requests) == 1


def test_eval_reuses_saved_vectors(requests, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    run.question_vectors(["a", "b"])
    assert len(run.question_vectors(["a", "b", "c"])) == 3
    assert [len(batch) for batch in requests] == [2, 1]


def test_long_quota_wait_fails_at_once(monkeypatch):
    calls = []

    def handler(request):
        calls.append(1)
        body = {"error": {"message": "quota", "details": [{"retryDelay": "64235s"}]}}
        return httpx.Response(429, text=json.dumps(body))

    monkeypatch.setattr(gemini, "client", httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(settings, "gemini_api_key", SecretStr("k"))
    with pytest.raises(gemini.ModelError) as caught:
        gemini.call("m", "generateContent", {}, attempts=6, max_wait=65)
    assert caught.value.kind == "busy" and len(calls) == 1
