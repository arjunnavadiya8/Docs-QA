import json
import logging
from collections.abc import Iterator
from itertools import chain
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, StringConstraints

from langchain_qdrant import QdrantVectorStore
from qdrant_client.http.exceptions import ApiException

from app.config import settings
from app.rag import ModelError, NotIndexed, answer_question, get_store, stream_answer

log = logging.getLogger(__name__)
Store = Annotated[QdrantVectorStore, Depends(get_store)]
app = FastAPI(title="Kubernetes docs Q&A")


class Question(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=3, max_length=1000)
    ]
    include_context: bool = False  # Also return the retrieved text, for evaluation.


class Source(BaseModel):
    title: str
    section: str
    url: str


class Excerpt(Source):
    text: str
    aliases: list[str]


class Answer(BaseModel):
    answer: str
    refused: bool
    refusal_reason: Literal["unrelated", "not_covered"] | None
    sources: list[Source]
    context: list[Excerpt] | None = None
    model: str | None  # Which language model decided; null if none was needed.


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorReply(BaseModel):
    error: ErrorDetail


def error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


@app.exception_handler(RequestValidationError)
def invalid_input(request: Request, exc: RequestValidationError) -> JSONResponse:
    first = exc.errors()[0]
    where = ".".join(str(part) for part in first["loc"] if part != "body")
    return error(422, "invalid_input", f"{where}: {first['msg']}" if where else first["msg"])


def describe(exc: Exception) -> tuple[int, str, str]:
    """Status, code and a message that is safe to show. Details go to the log only."""
    log.error("%s: %s", type(exc).__name__, exc)
    # Qdrant replies 404 when the collection does not exist.
    if isinstance(exc, NotIndexed) or getattr(exc, "status_code", None) == 404:
        return 503, "not_indexed", "The documentation has not been indexed yet."
    if isinstance(exc, ApiException):
        return 503, "database_unavailable", "The search database is unavailable."
    if exc.kind == "timeout":
        return 504, "llm_timeout", "The language model took too long. Please try again."
    if exc.kind == "busy":
        return 503, "llm_busy", "The language model is busy or over quota. Try again later."
    return 502, "llm_error", "The language model service failed."


@app.exception_handler(NotIndexed)
@app.exception_handler(ApiException)
@app.exception_handler(ModelError)
def dependency_failed(request: Request, exc: Exception) -> JSONResponse:
    return error(*describe(exc))


@app.exception_handler(Exception)
def unexpected(request: Request, exc: Exception) -> JSONResponse:
    return error(500, "internal_error", "Something went wrong.")


@app.post(
    "/ask",
    response_model=Answer,
    responses={code: {"model": ErrorReply} for code in (422, 502, 503, 504)},
)
def ask(body: Question, store: Store) -> dict:
    """Answer from the documentation. Refusals are normal replies with `refused: true`."""
    reply = answer_question(body.question, store)
    if not body.include_context:
        reply["context"] = None
    return reply


@app.post("/ask/stream", responses={code: {"model": ErrorReply} for code in (422, 502, 503, 504)})
def ask_stream(body: Question, store: Store) -> StreamingResponse:
    """Like /ask, but sends the answer in parts, as one JSON object per line.

    `text` adds to the answer, `restart` discards the text so far, `done` is the full reply as /ask
    returns it, and `error` reports a failure after the reply had started.
    """
    events = stream_answer(body.question, store)
    first = next(events)  # Failures before the first part still get a proper status code.

    def lines() -> Iterator[str]:
        try:
            for event in chain([first], events):
                if event["type"] == "done" and not body.include_context:
                    event["context"] = None
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except (ApiException, ModelError) as exc:
            _, code, message = describe(exc)
            yield json.dumps({"type": "error", "code": code, "message": message}) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")


@app.get("/health")
def health(store: Store) -> JSONResponse:
    """200 when the service can answer questions, 503 when something is missing."""
    chunks = 0
    try:
        if store.client.collection_exists(store.collection_name):
            chunks = store.client.count(store.collection_name).count
        database = "ok" if chunks else "not_indexed"
    except ApiException:
        database = "unreachable"
    has_key = bool(settings.gemini_api_key.get_secret_value())
    healthy = database == "ok" and has_key
    return JSONResponse(
        {
            "status": "ok" if healthy else "degraded",
            "database": database,
            "chunks": chunks,
            "gemini_key": "set" if has_key else "missing",
        },
        status_code=200 if healthy else 503,
    )
