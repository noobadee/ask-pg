"""Tests for how the API handles query embedding failures and cleanup."""

from typing import cast

from fastapi.testclient import TestClient
from psycopg_pool import ConnectionPool

from app.cloudflare_embedder import EmbeddingError
from app.generator import TextGenerator
from app.main import create_app
from tests.auth_helpers import AUTH_HEADERS


class FailingEmbedder:
    """Embedder whose every call fails, and that records being closed."""

    def __init__(self) -> None:
        self.closed = False

    def embed(self, query: str) -> str:
        raise EmbeddingError("Cloudflare returned HTTP 503: unavailable")

    def close(self) -> None:
        self.closed = True


class UnusedPool:
    """Pool that fails the test if the database is touched."""

    def close(self) -> None:
        return None

    def connection(self) -> None:
        raise AssertionError("the database must not be used")


def make_client(embedder: FailingEmbedder) -> TestClient:
    """Build a client whose app uses the given embedder and no real services."""
    app = create_app(
        load_embedder=lambda: embedder,
        connect=lambda: cast(ConnectionPool, UnusedPool()),
        load_generator=lambda: cast(TextGenerator, object()),
    )
    return TestClient(app, headers=AUTH_HEADERS)


def test_retrieve_returns_502_when_embedding_fails() -> None:
    # Arrange
    with make_client(FailingEmbedder()) as client:
        # Act
        response = client.post("/retrieve", json={"query": "vacuum"})

    # Assert
    assert response.status_code == 502
    assert response.json() == {"detail": "query embedding failed"}


def test_ask_returns_502_when_embedding_fails() -> None:
    # Arrange
    with make_client(FailingEmbedder()) as client:
        # Act
        response = client.post("/ask", json={"query": "vacuum"})

    # Assert
    assert response.status_code == 502


def test_ask_stream_returns_502_when_embedding_fails() -> None:
    # Arrange
    with make_client(FailingEmbedder()) as client:
        # Act
        response = client.post("/ask/stream", json={"query": "vacuum"})

    # Assert
    assert response.status_code == 502


def test_embedder_is_closed_at_shutdown() -> None:
    # Arrange
    embedder = FailingEmbedder()

    # Act
    with make_client(embedder):
        assert embedder.closed is False

    # Assert
    assert embedder.closed is True
