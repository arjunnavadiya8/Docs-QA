"""Small client for the Gemini REST API."""

import json
import re
import time
from collections.abc import Iterator
from functools import lru_cache

import httpx

from app.config import settings

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
BATCH_SIZE = 50
RETRYABLE = {429, 500, 502, 503, 504}

# Kept open between questions, which saves about 0.4 seconds per request.
client = httpx.Client()


class ModelError(Exception):
    """The Gemini API failed or returned something unusable."""

    def __init__(self, message: str, kind: str = "error"):
        super().__init__(message)
        self.kind = kind  # "timeout", "busy" or "error"


def call(model: str, method: str, body: dict, attempts: int = 2, max_wait: float = 5) -> dict:
    key = settings.gemini_api_key.get_secret_value()
    if not key:
        raise ModelError("GEMINI_API_KEY is not set")
    error, kind = "", "error"
    for attempt in range(1, attempts + 1):
        wait = min(2.0**attempt, max_wait)
        try:
            response = client.post(
                f"{BASE_URL}/{model}:{method}",
                headers={"x-goog-api-key": key},
                json=body,
                timeout=settings.llm_timeout_seconds,
            )
            if response.status_code == 200:
                return response.json()
            error = f"HTTP {response.status_code}: {_message(response)}"
            kind = "busy" if response.status_code in (429, 503) else "error"
            if response.status_code not in RETRYABLE:
                break
            # Rate-limit replies say how long to wait, e.g. "retryDelay": "31s".
            hint = re.search(r'"retryDelay":\s*"([\d.]+)s"', response.text)
            if hint:
                wait = float(hint.group(1)) + 1
                if wait > max_wait:
                    break
        except httpx.TransportError as exc:
            error = type(exc).__name__
            kind = "timeout" if isinstance(exc, httpx.TimeoutException) else "error"
        except ValueError:
            error, kind = "invalid JSON in reply", "error"
        if attempt < attempts:
            time.sleep(wait)
    raise ModelError(f"{model} failed: {error}", kind)


def stream(model: str, body: dict, wait: float) -> Iterator[dict]:
    """Yield a reply piece by piece. Fails if nothing arrives for `wait` seconds. No retries."""
    key = settings.gemini_api_key.get_secret_value()
    if not key:
        raise ModelError("GEMINI_API_KEY is not set")
    try:
        with client.stream(
            "POST",
            f"{BASE_URL}/{model}:streamGenerateContent?alt=sse",
            headers={"x-goog-api-key": key},
            json=body,
            timeout=wait,
        ) as response:
            if response.status_code != 200:
                response.read()
                kind = "busy" if response.status_code in (429, 503) else "error"
                detail = f"HTTP {response.status_code}: {_message(response)}"
                raise ModelError(f"{model} failed: {detail}", kind)
            for line in response.iter_lines():
                if line.startswith("data:"):
                    yield json.loads(line[5:])
    except httpx.TransportError as exc:
        kind = "timeout" if isinstance(exc, httpx.TimeoutException) else "error"
        raise ModelError(f"{model} failed: {type(exc).__name__}", kind) from exc
    except ValueError as exc:
        raise ModelError(f"{model} failed: invalid JSON in reply") from exc


def _message(response: httpx.Response) -> str:
    try:
        return str(response.json()["error"]["message"])[:300]
    except (ValueError, KeyError, TypeError):
        return "no details"


def _embed(texts: list[str], **retry) -> list[list[float]]:
    model = settings.embedding_model
    vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        requests = [
            {
                "model": f"models/{model}",
                "content": {"parts": [{"text": text}]},
                "outputDimensionality": settings.embedding_dimensions,
            }
            for text in batch
        ]
        reply = call(model, "batchEmbedContents", {"requests": requests}, **retry)
        found = [item.get("values", []) for item in reply.get("embeddings", [])]
        if len(found) != len(batch) or any(
            len(vector) != settings.embedding_dimensions for vector in found
        ):
            raise ModelError(f"{model} returned unexpected embeddings")
        vectors.extend(found)
    return vectors


# gemini-embedding-2 tells queries and documents apart by these text prefixes.
def embed_documents(documents: list[tuple[str, str]]) -> list[list[float]]:
    """Embed (title, text) pairs. Waits out rate limits, as nobody is waiting."""
    texts = [f"title: {title} | text: {text}" for title, text in documents]
    return _embed(texts, attempts=6, max_wait=65)


def embed_queries(questions: list[str], **retry) -> list[list[float]]:
    return _embed([f"task: search result | query: {q}" for q in questions], **retry)


@lru_cache(maxsize=1000)  # The free tier allows 1,000 embeddings a day.
def embed_query(question: str) -> list[float]:
    return embed_queries([question])[0]
