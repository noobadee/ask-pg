"""REST wrapper around retrieval and answer generation.

Run with ``uvicorn app.main:create_app --factory --app-dir src``.
"""

import json
import logging
from collections.abc import AsyncGenerator, Callable, Iterator, Sequence
from contextlib import asynccontextmanager
from itertools import chain

import psycopg
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from psycopg.conninfo import make_conninfo
from psycopg_pool import ConnectionPool

from app.answer import Answer, AnswerEvent, TextDelta, answer_question, stream_answer
from app.auth import load_auth_settings
from app.cloudflare_embedder import EmbeddingError
from app.embedder import QueryEmbedder
from app.embedders import load_query_embedder_from_env
from app.generator import GenerationError, TextGenerator, load_anthropic_generator
from app.protection import install_protection, load_protection_settings
from app.schemas import (
    AskRequest,
    AskResponse,
    PassageOut,
    RetrieveRequest,
    RetrieveResponse,
    SourceOut,
)
from ingest.vector_store.__main__ import connection_settings
from retrieval.retrieve.expand import Passage, expand
from retrieval.retrieve.retriever import RetrieverConfig, retrieve

logger = logging.getLogger(__name__)


def open_pool() -> ConnectionPool:
    """Open a connection pool and check that the database is reachable.

    Returns:
        The open pool.

    Raises:
        psycopg_pool.PoolTimeout: If no connection can be made.
    """

    pool = ConnectionPool(
        make_conninfo("", **connection_settings()),
        min_size=1,
        max_size=4,
        check=ConnectionPool.check_connection,
        open=False,
    )

    pool.open(wait=True)

    return pool


def to_response(answer: Answer) -> AskResponse:
    """Convert an answer to its response body.

    Args:
        answer: The generated answer.

    Returns:
        The response body.
    """

    return AskResponse(
        answer=answer.text,
        answered=answer.answered,
        sources=[SourceOut.model_validate(source) for source in answer.sources],
    )


def format_event(event: str, data: str) -> str:
    """Frame one server-sent event.

    Args:
        event: Event name.
        data: Single-line payload, normally JSON.

    Returns:
        The event as text.
    """

    return f"event: {event}\ndata: {data}\n\n"


def encode_events(events: Iterator[AnswerEvent]) -> Iterator[str]:
    """Encode answer events as server-sent events.

    A generation failure after streaming has started becomes an error event,
    because the HTTP status has already been sent.

    Args:
        events: Events from stream_answer.

    Yields:
        Encoded events.
    """

    try:
        for event in events:
            if isinstance(event, TextDelta):
                yield format_event("delta", json.dumps({"text": event.text}))
            else:
                yield format_event("done", to_response(event.answer).model_dump_json())
    except GenerationError:
        logger.exception("answer generation failed mid-stream")

        yield format_event("error", json.dumps({"detail": "answer generation failed"}))


def create_app(
    load_embedder: Callable[[], QueryEmbedder] = load_query_embedder_from_env,
    connect: Callable[[], ConnectionPool] = open_pool,
    load_generator: Callable[[], TextGenerator] = load_anthropic_generator,
) -> FastAPI:
    """Build the application.

    Args:
        load_embedder: Creates the query embedder at startup.
        connect: Creates the connection pool at startup.
        load_generator: Creates the text generator at startup.

    Returns:
        The application.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        app.state.embedder = load_embedder()
        app.state.generator = load_generator()
        app.state.pool = connect()
        try:
            yield
        finally:
            app.state.pool.close()
            close_embedder = getattr(app.state.embedder, "close", None)
            if callable(close_embedder):
                close_embedder()

    app = FastAPI(title="PostgreSQL docs assistant", lifespan=lifespan)

    def fetch_passages(request: RetrieveRequest) -> Sequence[Passage]:
        """Retrieve and expand the passages that match a request.

        Args:
            request: The retrieval parameters.

        Returns:
            The passages, best first.

        Raises:
            HTTPException: With status 502 if query embedding fails.
            HTTPException: With status 503 if the database fails.
        """

        try:
            vector = app.state.embedder.embed(request.query)
        except EmbeddingError as error:
            logger.exception("query embedding failed")
            raise HTTPException(502, "query embedding failed") from error
        config = RetrieverConfig(top_k=request.top_k, use_keywords=request.use_keywords)

        try:
            with app.state.pool.connection() as connection:
                hits = retrieve(connection, vector, request.query, config)
                return expand(connection, hits)
        except psycopg.Error as error:
            logger.exception("retrieval query failed")
            raise HTTPException(503, "database unavailable") from error

    @app.get("/health")
    def health() -> dict[str, str]:
        """Report that the process is up and the model has loaded."""

        return {"status": "ok"}

    # Plain functions run in a worker thread, so embedding and generation do
    # not block the event loop.
    @app.post("/retrieve")
    def retrieve_passages(request: RetrieveRequest) -> RetrieveResponse:
        """Return the passages that best match a question."""

        passages = fetch_passages(request)

        return RetrieveResponse(
            passages=[PassageOut.model_validate(passage) for passage in passages]
        )

    @app.post("/ask")
    def ask(request: AskRequest) -> AskResponse:
        """Answer a question from the documentation, with citations."""

        passages = fetch_passages(request)

        try:
            answer = answer_question(request.query, passages, app.state.generator)
        except GenerationError as error:
            logger.exception("answer generation failed")

            raise HTTPException(502, "answer generation failed") from error

        return to_response(answer)

    @app.post("/ask/stream")
    def ask_stream(request: AskRequest) -> StreamingResponse:
        """Stream an answer to a question as server-sent events."""

        passages = fetch_passages(request)
        events = stream_answer(request.query, passages, app.state.generator)

        # Pull the first event now so a failure before any text still gets a
        # proper HTTP status.
        try:
            first = next(events)
        except GenerationError as error:
            logger.exception("answer generation failed")

            raise HTTPException(502, "answer generation failed") from error

        return StreamingResponse(
            encode_events(chain([first], events)),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    install_protection(app, load_protection_settings(), load_auth_settings())

    return app
