"""The web page, run with Streamlit's test tool and a fake API."""

import json
from contextlib import nullcontext

import httpx
import pytest

from app.config import ROOT

testing = pytest.importorskip("streamlit.testing.v1", reason="Streamlit is not installed")

SOURCE = {"title": "Pods", "section": "What is a Pod?", "url": "https://x.test/#a"}
REFUSED = {"type": "done", "answer": "Not covered.", "refused": True, "sources": []}


def events(*items):
    return httpx.Response(200, text="".join(json.dumps(item) + "\n" for item in items))


def show(monkeypatch, reply):
    """Ask a question on the page while the API gives this reply."""
    sent = []

    def stream(method, url, json, timeout):
        sent.append((url, json))
        if isinstance(reply, Exception):
            raise reply
        return nullcontext(reply)

    monkeypatch.setattr(httpx, "stream", stream)
    page = testing.AppTest.from_file(str(ROOT / "ui" / "app.py"), default_timeout=30).run()
    page.text_input[0].set_value("What is a Pod?")
    page.button[0].click().run()
    assert not page.exception
    assert len(sent) == 1 and sent[0][0].endswith("/ask/stream")
    assert sent[0][1] == {"question": "What is a Pod?"}
    return page


def test_answer_with_sources(monkeypatch):
    body = {"answer": "A group of containers.", "refused": False, "sources": [SOURCE]}
    parts = [
        {"type": "text", "text": "Wrong start."},
        {"type": "restart"},
        {"type": "text", "text": "A group "},
        {"type": "text", "text": "of containers."},
        {"type": "done"} | body,
    ]
    page = show(monkeypatch, events(*parts))
    text = "\n".join(item.value for item in page.markdown)
    assert "A group of containers." in text and "Wrong start." not in text
    assert "[Pods > What is a Pod?](https://x.test/#a)" in text
    assert not page.warning and not page.error


def test_refusal_is_clearly_marked(monkeypatch):
    page = show(monkeypatch, events(REFUSED))
    assert "Question refused" in page.warning[0].value
    assert not page.subheader


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (httpx.Response(503, json={"error": {"code": "x", "message": "Busy."}}), "Busy."),
        (httpx.Response(502, text="<html>"), "unexpected reply"),
        (events({"type": "text", "text": "A"}, {"type": "error", "message": "Failed."}), "Failed."),
        (events({"type": "text", "text": "A"}), "unexpected reply"),
        (httpx.ConnectError("refused"), "Cannot reach the API"),
        (httpx.ReadTimeout("slow"), "too long"),
    ],
)
def test_errors_are_shown(monkeypatch, reply, expected):
    page = show(monkeypatch, reply)
    assert expected in page.error[0].value
