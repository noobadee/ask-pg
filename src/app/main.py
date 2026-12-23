"""REST wrapper around retrieval and answer generation.

Run with ``uvicorn app.main:create_app --factory --app-dir src``.
"""

import json
import logging
import os
from collections.abc import AsyncGenerator, Callable, Iterator, Sequence
from contextlib import asynccontextmanager
from itertools import chain

import psycopg
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from psycopg.conninfo import make_conninfo
from psycopg_pool import ConnectionPool

from app.answer import Answer, AnswerEvent, TextDelta, answer_question, stream_answer
from app.auth import load_auth_settings
from app.cloudflare_embedder import EmbeddingError
from app.embedder import QueryEmbedder
from app.embedders import load_query_embedder_from_env
from app.follow_up import build_retrieval_query, rewrite_question
from app.generator import GenerationError, TextGenerator, load_anthropic_generator
from app.protection import install_protection, load_protection_settings
from app.schemas import (
    AskRequest,
    AskResponse,
    PassageOut,
    RetrieveRequest,
    RetrieveResponse,
    SessionResponse,
    SourceOut,
    TurnOut,
)
from app.session_store import (
    MAX_TURNS,
    Session,
    SessionChangedError,
    SessionFullError,
    SessionStore,
    Turn,
)
from ingest.vector_store.__main__ import connection_settings
from retrieval.retrieve.expand import Passage, expand
from retrieval.retrieve.retriever import RetrieverConfig, retrieve

logger = logging.getLogger(__name__)

SESSION_FULL_MESSAGE = (
    "This session has reached its question limit. Start a new session."
)


def _open_checked_pool(settings: dict[str, str]) -> ConnectionPool:
    """Open a pool and wait until it can connect."""

    pool = ConnectionPool(
        make_conninfo("", **settings),
        min_size=1,
        max_size=4,
        check=ConnectionPool.check_connection,
        open=False,
    )

    pool.open(wait=True)

    return pool


def open_pool() -> ConnectionPool:
    """Open a connection pool and check that the database is reachable.

    Returns:
        The open pool.

    Raises:
        psycopg_pool.PoolTimeout: If no connection can be made.
    """

    return _open_checked_pool(connection_settings())


def open_session_store() -> SessionStore:
    """Open the session store, which logs in with its own database role.

    Returns:
        The store.

    Raises:
        ValueError: If a setting is missing.
        psycopg_pool.PoolTimeout: If no connection can be made.
    """

    user = os.environ.get("SESSIONS_POSTGRES_USER")
    password = os.environ.get("SESSIONS_POSTGRES_PASSWORD")
    if not (user and password):
        raise ValueError(
            "SESSIONS_POSTGRES_USER and SESSIONS_POSTGRES_PASSWORD must be set"
        )
    settings = connection_settings() | {"user": user, "password": password}
    return SessionStore(_open_checked_pool(settings))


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


def encode_events(
    events: Iterator[AnswerEvent], on_done: Callable[[Answer], None]
) -> Iterator[str]:
    """Encode answer events as server-sent events.

    A generation failure after streaming has started becomes an error event,
    because the HTTP status has already been sent.

    Args:
        events: Events from stream_answer.
        on_done: Called with the complete answer before the done event.

    Yields:
        Encoded events.
    """

    try:
        for event in events:
            if isinstance(event, TextDelta):
                yield format_event("delta", json.dumps({"text": event.text}))
            else:
                on_done(event.answer)
                yield format_event("done", to_response(event.answer).model_dump_json())
    except GenerationError:
        logger.exception("answer generation failed mid-stream")

        yield format_event("error", json.dumps({"detail": "answer generation failed"}))


def create_app(
    load_embedder: Callable[[], QueryEmbedder] = load_query_embedder_from_env,
    connect: Callable[[], ConnectionPool] = open_pool,
    load_generator: Callable[[], TextGenerator] = load_anthropic_generator,
    load_sessions: Callable[[], SessionStore] = open_session_store,
) -> FastAPI:
    """Build the application.

    Args:
        load_embedder: Creates the query embedder at startup.
        connect: Creates the connection pool at startup.
        load_generator: Creates the text generator at startup.
        load_sessions: Creates the session store at startup.

    Returns:
        The application.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        app.state.embedder = load_embedder()
        app.state.generator = load_generator()
        app.state.pool = connect()
        app.state.sessions = load_sessions()
        try:
            yield
        finally:
            app.state.sessions.close()
            app.state.pool.close()
            close_embedder = getattr(app.state.embedder, "close", None)
            if callable(close_embedder):
                close_embedder()

    app = FastAPI(title="PostgreSQL docs assistant", lifespan=lifespan)

    def fetch_passages(request: RetrieveRequest, search_text: str) -> Sequence[Passage]:
        """Retrieve and expand the passages that match a request.

        Args:
            request: The retrieval parameters.
            search_text: Text to embed; may include the previous question.

        Returns:
            The passages, best first.

        Raises:
            HTTPException: With status 502 if query embedding fails.
            HTTPException: With status 503 if the database fails.
        """

        try:
            vector = app.state.embedder.embed(search_text)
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

    def open_session(user_id: str) -> Session:
        """Load the user's session, turning failures into HTTP errors."""

        try:
            return app.state.sessions.open(user_id)
        except (psycopg.Error, SessionChangedError) as error:
            logger.exception("session load failed")
            raise HTTPException(503, "database unavailable") from error

    def prepare(
        request: AskRequest, user_id: str
    ) -> tuple[Session, list[tuple[str, str]], Sequence[Passage]]:
        """Check the session limit, then retrieve for this question.

        Raises:
            HTTPException: With status 409 if the session is full, before
                any paid call.
        """

        session = open_session(user_id)
        if session.is_full:
            raise HTTPException(409, SESSION_FULL_MESSAGE)
        history = [(turn.question, turn.answer.text) for turn in session.turns]
        try:
            search_text = rewrite_question(request.query, history, app.state.generator)
        except GenerationError:
            logger.exception("question rewrite failed")
            search_text = build_retrieval_query(request.query, history)
        return session, history, fetch_passages(request, search_text)

    def save_turn(session: Session, question: str, answer: Answer) -> None:
        """Save a turn; a failure must not lose an answer already paid for."""

        try:
            app.state.sessions.add_turn(session.id, Turn(question, answer))
        except (psycopg.Error, SessionChangedError, SessionFullError):
            logger.exception("turn not saved")

    @app.get("/health")
    def health() -> dict[str, str]:
        """Report that the process is up and the model has loaded."""

        return {"status": "ok"}

    # Plain functions run in a worker thread, so embedding and generation do
    # not block the event loop.
    @app.post("/retrieve")
    def retrieve_passages(request: RetrieveRequest) -> RetrieveResponse:
        """Return the passages that best match a question."""

        passages = fetch_passages(request, request.query)

        return RetrieveResponse(
            passages=[PassageOut.model_validate(passage) for passage in passages]
        )

    @app.get("/session")
    def get_session(http_request: Request) -> SessionResponse:
        """Return the signed-in user's conversation."""

        session = open_session(http_request.state.user_id)

        return SessionResponse(
            turns=[
                TurnOut(question=turn.question, **to_response(turn.answer).model_dump())
                for turn in session.turns
            ],
            max_turns=MAX_TURNS,
        )

    @app.delete("/session", status_code=204)
    def delete_session(http_request: Request) -> None:
        """Delete the conversation, so the next question starts a new one."""

        try:
            app.state.sessions.delete(http_request.state.user_id)
        except psycopg.Error as error:
            logger.exception("session delete failed")
            raise HTTPException(503, "database unavailable") from error

    @app.post("/ask")
    def ask(request: AskRequest, http_request: Request) -> AskResponse:
        """Answer a question from the documentation, with citations."""

        session, history, passages = prepare(request, http_request.state.user_id)

        try:
            answer = answer_question(
                request.query, passages, app.state.generator, history
            )
        except GenerationError as error:
            logger.exception("answer generation failed")

            raise HTTPException(502, "answer generation failed") from error

        save_turn(session, request.query, answer)

        return to_response(answer)

    @app.post("/ask/stream")
    def ask_stream(request: AskRequest, http_request: Request) -> StreamingResponse:
        """Stream an answer to a question as server-sent events."""

        session, history, passages = prepare(request, http_request.state.user_id)
        events = stream_answer(request.query, passages, app.state.generator, history)

        # Pull the first event now so a failure before any text still gets a
        # proper HTTP status.
        try:
            first = next(events)
        except GenerationError as error:
            logger.exception("answer generation failed")

            raise HTTPException(502, "answer generation failed") from error

        return StreamingResponse(
            encode_events(
                chain([first], events),
                lambda answer: save_turn(session, request.query, answer),
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    install_protection(app, load_protection_settings(), load_auth_settings())

    return app
