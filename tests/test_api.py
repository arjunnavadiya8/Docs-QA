"""API behaviour with a fake database and a fake Gemini."""

import json

import pytest
from pydantic import SecretStr
from fastapi.testclient import TestClient

from app import answer as module
from app.api import app, get_store
from app.config import settings
from app.gemini import ModelError
from app.store import Store, StoreError

CHUNKS = [
    {"title": "P", "section": "A", "source_url": "https://x.test/#a", "text": "one"},
    {"title": "P", "section": "A", "source_url": "https://x.test/#a", "text": "two"},
    {"title": "Q", "section": "B", "source_url": "https://x.test/#b", "text": "three"},
]


class FakeStore:
    similarity = 0.8

    def search(self, vector, limit):
        return [chunk | {"score": self.similarity} for chunk in CHUNKS]


def reply(answerable=True, answer="Yes.", ids=(1,)):
    text = json.dumps({"answerable": answerable, "source_ids": list(ids), "answer": answer})
    return {"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}]}


@pytest.fixture
def api(monkeypatch):
    """Client plus a list of replies (or errors) Gemini gives, in order."""
    replies, models = [], []

    def fake_stream(model, body, wait):
        """Send the reply three characters at a time, as awkwardly as a real stream could."""
        models.append(model)
        item = replies.pop(0)
        if isinstance(item, Exception):
            raise item
        for candidate in item.get("candidates", []):
            text = candidate["content"]["parts"][0]["text"]
            for start in range(0, len(text), 3):
                yield {"candidates": [{"content": {"parts": [{"text": text[start : start + 3]}]}}]}
        if "promptFeedback" in item:
            yield item

    monkeypatch.setattr(module, "embed_query", lambda question: [0.0])
    monkeypatch.setattr(module, "stream", fake_stream)
    monkeypatch.setattr(settings, "groq_api_key", SecretStr(""))
    store = FakeStore()
    app.dependency_overrides[get_store] = lambda: store
    client = TestClient(app, raise_server_exceptions=False)
    client.replies, client.models, client.store = replies, models, store
    yield client
    app.dependency_overrides.clear()


def ask(api, question="What is a Pod?"):
    return api.post("/ask", json={"question": question})


def test_answer_has_unique_sources_and_drops_invented_ones(api):
    api.replies.append(reply(ids=[2, 1, 3, 99, 0, -1]))
    body = ask(api).json()
    assert body["refused"] is False and body["refusal_reason"] is None
    assert [s["url"] for s in body["sources"]] == ["https://x.test/#a", "https://x.test/#b"]


def test_uncovered_question_is_refused_with_no_sources(api):
    api.replies.append(reply(answerable=False, answer="I think...", ids=[1]))
    response = ask(api)
    assert response.status_code == 200
    body = response.json()
    assert (body["refused"], body["refusal_reason"], body["sources"]) == (True, "not_covered", [])
    assert "I think" not in body["answer"]


def test_unrelated_question_is_refused_without_calling_the_model(api):
    api.store.similarity = 0.4
    assert ask(api).json()["refusal_reason"] == "unrelated"
    assert api.models == []


@pytest.mark.parametrize(
    "bad", [reply(ids=[]), reply(answer=" "), reply(answer="Set it to `"), reply(answer="It is 60."), reply(answer="It is 1."), {"candidates": []}, {}, ModelError("x", "busy")]
)
def test_second_model_is_used_when_the_first_fails(api, bad):
    api.replies.extend([bad, reply()])
    assert ask(api).json()["answer"] == "Yes."
    assert len(set(api.models)) == 2


def test_blocked_prompt_is_a_refusal(api):
    api.replies.append({"promptFeedback": {"blockReason": "SAFETY"}})
    assert ask(api).json()["refusal_reason"] == "blocked"


@pytest.mark.parametrize(
    ("kind", "status", "code"),
    [("timeout", 504, "llm_timeout"), ("busy", 503, "llm_busy"), ("error", 502, "llm_error")],
)
def test_model_failures(api, kind, status, code):
    api.replies.extend([ModelError("secret detail", kind)] * 3)
    response = ask(api)
    assert response.status_code == status and response.json()["error"]["code"] == code
    assert "secret detail" not in response.text


def test_database_down(api):
    down = Store()
    down.client.base_url = "http://127.0.0.1:9"
    app.dependency_overrides[get_store] = lambda: down
    response = ask(api)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "database_unavailable"
    assert api.get("/health").json()["database"] == "unreachable"


def test_not_indexed(api, monkeypatch):
    def missing(vector, limit):
        raise StoreError("404", "not_indexed")

    monkeypatch.setattr(api.store, "search", missing)
    assert ask(api).json()["error"]["code"] == "not_indexed"


@pytest.mark.parametrize(
    "body", [{}, {"question": "   "}, {"question": 5}, {"question": "x" * 1001}, {"q": "hello"}]
)
def test_bad_input(api, body):
    response = api.post("/ask", json=body)
    assert response.status_code == 422 and response.json()["error"]["code"] == "invalid_input"


def test_broken_json(api):
    response = api.post("/ask", content="{", headers={"content-type": "application/json"})
    assert response.status_code == 422


def test_unexpected_error_is_hidden(api):
    api.replies.append(RuntimeError("internal path"))
    response = ask(api)
    assert response.status_code == 500 and "internal path" not in response.text


def test_groq_is_the_backup_when_its_key_is_set(api, monkeypatch):
    monkeypatch.setattr(settings, "groq_api_key", SecretStr("k"))
    answer = {"answerable": True, "answer": "From Groq.", "source_ids": [3]}
    monkeypatch.setattr(module, "ask_groq", lambda *args: [json.dumps(answer)])
    api.replies.append(ModelError("x", "busy"))
    body = ask(api).json()
    assert body["answer"] == "From Groq." and body["sources"][0]["title"] == "Q"
    assert body["model"] == settings.groq_model


def test_unsupported_answers_are_never_shown(api):
    api.replies.extend([reply(answer="Use `emptyDir`.")] * 3)
    response = ask(api)
    assert response.status_code == 502 and "emptyDir" not in response.text


def test_first_model_gets_a_second_chance(api):
    api.replies.extend([ModelError("x", "busy"), ModelError("y"), reply()])
    assert ask(api).json()["answer"] == "Yes."
    assert api.models[0] == api.models[2] != api.models[1]


def test_excerpt_numbers_are_removed(api):
    api.replies.append(reply(answer="It is fixed (excerpt 2). Delete it (excerpts 1 and 3)."))
    assert ask(api).json()["answer"] == "It is fixed. Delete it."


def test_page_introduction_has_a_section_name(api, monkeypatch):
    chunk = {"title": "P", "section": "", "source_url": "https://x.test/", "text": "one"}
    monkeypatch.setattr(api.store, "search", lambda vector, limit: [chunk | {"score": 0.8}])
    api.replies.append(reply())
    assert ask(api).json()["sources"][0]["section"] == "Introduction"


def test_context_is_only_returned_on_request(api):
    api.replies.extend([reply(), reply()])
    assert ask(api).json()["context"] is None
    body = api.post("/ask", json={"question": "What is a Pod?", "include_context": True}).json()
    assert body["context"] == ["one", "two", "three"]


def stream_events(api):
    response = api.post("/ask/stream", json={"question": "What is a Pod?"})
    assert response.status_code == 200
    return [json.loads(line) for line in response.text.splitlines()]


def joined(events):
    """What a reader ends up seeing."""
    text = ""
    for event in events:
        text = text + event["text"] if event["type"] == "text" else text
        text = "" if event["type"] == "restart" else text
    return text


LONG = 'First "one". Then two:\n\n```yaml\none: two\n\nthree: one\n```\n\n1. One \u00e9.\n2. Two (excerpt 2).'


def test_stream_sends_whole_sentences_and_unbroken_code(api):
    api.replies.append(reply(answer=LONG))
    events = stream_events(api)
    texts = [e["text"] for e in events if e["type"] == "text"]
    assert len(texts) >= 4 and texts[0] == 'First "one". '
    assert all(t.count("```") % 2 == 0 for t in texts)
    assert events[-1]["type"] == "done" and events[-1]["sources"]
    assert joined(events) == events[-1]["answer"] == LONG.replace(" (excerpt 2)", "")


def test_stream_never_sends_an_unsupported_sentence(api):
    api.replies.extend([reply(answer="It is one. It is 60. More."), reply(answer="It is two.")])
    events = stream_events(api)
    assert not any("60" in e.get("text", "") for e in events)
    assert "restart" in [e["type"] for e in events]
    assert joined(events) == "It is two." == events[-1]["answer"]


def test_stream_refusal_sends_no_text(api):
    api.replies.append(reply(answerable=False, answer="Maybe one. Or two. ", ids=[1]))
    events = stream_events(api)
    assert [e["type"] for e in events] == ["done"] and events[0]["refused"]


def test_stream_without_valid_source_shows_nothing_first(api):
    api.replies.extend([reply(answer="One. Two. ", ids=[99]), reply()])
    assert joined(stream_events(api)) == "Yes."


def test_stream_failure_before_the_first_part_has_a_status(api):
    api.replies.extend([ModelError("x", "busy")] * 3)
    response = api.post("/ask/stream", json={"question": "What is a Pod?"})
    assert response.status_code == 503 and response.json()["error"]["code"] == "llm_busy"


def test_stream_failure_after_the_start_is_an_error_event(api):
    api.replies.extend([reply(answer="It is one. It is 60. ")] * 3)
    events = stream_events(api)
    assert events[-1]["type"] == "error" and events[-1]["code"] == "llm_error"
    assert joined(events) == ""
