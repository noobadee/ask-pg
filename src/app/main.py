"""REST wrapper around the retriever.

Run with ``uvicorn api.app:create_app --factory --app-dir src``.
"""

import logging
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager

import psycopg
from fastapi import FastAPI, HTTPException
from psycopg.conninfo import make_conninfo
from psycopg_pool import ConnectionPool

from app.embedder import QueryEmbedder, load_local_embedder
from app.schemas import PassageOut, RetrieveRequest, RetrieveResponse
from ingest.vector_store.__main__ import connection_settings
from retrieval.retrieve.expand import expand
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
) -> FastAPI:
    """Build the application.

    Args:
        load_embedder: Creates the query embedder at startup.
        connect: Creates the connection pool at startup.

    Returns:
        The application.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        app.state.embedder = load_embedder()
        app.state.pool = connect()
        try:
            yield
        finally:
            app.state.pool.close()

    app = FastAPI(title="PostgreSQL docs retrieval", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        """Report that the process is up and the model has loaded."""
        return {"status": "ok"}

    # A plain function runs in a worker thread, so embedding does not block the loop.
    @app.post("/retrieve")
    def retrieve_passages(request: RetrieveRequest) -> RetrieveResponse:
        """Return the passages that best match a question."""

        vector = app.state.embedder.embed(request.query)
        config = RetrieverConfig(top_k=request.top_k, use_keywords=request.use_keywords)

        try:
            with app.state.pool.connection() as connection:
                hits = retrieve(connection, vector, request.query, config)
                passages = expand(connection, hits)
        except psycopg.Error as error:
            logger.exception("retrieval query failed")
            raise HTTPException(503, "database unavailable") from error

        return RetrieveResponse(
            passages=[PassageOut.model_validate(passage) for passage in passages]
        )

    return app
