"""REST wrapper around retrieval and answer generation.

Run with ``uvicorn app.main:create_app --factory --app-dir src``.
"""

import logging
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import asynccontextmanager

import psycopg
from fastapi import FastAPI, HTTPException
from psycopg.conninfo import make_conninfo
from psycopg_pool import ConnectionPool

from app.answer import answer_question
from app.embedder import QueryEmbedder, load_local_embedder
from app.generator import GenerationError, TextGenerator, load_anthropic_generator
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


def create_app(
    load_embedder: Callable[[], QueryEmbedder] = load_local_embedder,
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

    app = FastAPI(title="PostgreSQL docs assistant", lifespan=lifespan)

    def fetch_passages(request: RetrieveRequest) -> Sequence[Passage]:
        """Retrieve and expand the passages that match a request.

        Args:
            request: The retrieval parameters.

        Returns:
            The passages, best first.

        Raises:
            HTTPException: With status 503 if the database fails.
        """

        vector = app.state.embedder.embed(request.query)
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

        return AskResponse(
            answer=answer.text,
            answered=answer.answered,
            sources=[SourceOut.model_validate(source) for source in answer.sources],
        )

    return app
