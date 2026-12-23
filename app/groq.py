"""Backup language model, used when Gemini cannot answer."""

import httpx

from app.config import settings
from app.gemini import ModelError

URL = "https://api.groq.com/openai/v1/chat/completions"
client = httpx.Client()  # Kept open between questions.

SCHEMA = {
    "type": "object",
    "properties": {
        "check": {"type": "string"},
        "answerable": {"type": "boolean"},
        "source_ids": {"type": "array", "items": {"type": "integer"}},
        "answer": {"type": "string"},
    },
    "required": ["check", "answerable", "source_ids", "answer"],
    "additionalProperties": False,
}


def ask_groq(model: str, instructions: str, prompt: str, wait: float) -> list[str]:
    """The reply in one piece: Groq does not stream replies that must follow a schema."""
    try:
        response = client.post(
            URL,
            headers={"Authorization": f"Bearer {settings.groq_api_key.get_secret_value()}"},
            json={
                "model": model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": prompt},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "answer", "strict": True, "schema": SCHEMA},
                },
            },
            timeout=wait,
        )
    except httpx.TransportError as exc:
        kind = "timeout" if isinstance(exc, httpx.TimeoutException) else "error"
        raise ModelError(f"{model} failed: {type(exc).__name__}", kind) from exc
    if response.status_code != 200:
        kind = "busy" if response.status_code in (429, 503) else "error"
        raise ModelError(f"{model} failed: HTTP {response.status_code}", kind)
    try:
        return [response.json()["choices"][0]["message"]["content"] or ""]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ModelError(f"{model} returned an unreadable reply") from exc
