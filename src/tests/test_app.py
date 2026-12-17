"""Tests for the REST wrapper, with a fake embedder and database."""

from unittest.mock import MagicMock

import psycopg
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.embedder import LocalEmbedder

HIT = ("a:000", "a", None, 0, "guide", "url", "body", 0.5, 1, None)
CHUNK = ("a", "a:000", 10, "body")


def make_pool() -> MagicMock:
    """Build a pool whose connection answers both queries.

    Returns:
        The mocked pool.
    """
    pool = MagicMock()
    connection = pool.connection.return_value.__enter__.return_value
    connection.execute.return_value.fetchall.side_effect = [[HIT], [CHUNK]]
    return pool


def test_retrieve_returns_passages_and_closes_the_pool() -> None:
    pool = make_pool()
    app = create_app(lambda: LocalEmbedder(lambda _: [1.0]), lambda: pool)

    with TestClient(app) as client:
        response = client.post("/retrieve", json={"query": "question"})

    assert response.json()["passages"][0]["chunk_ids"] == ["a:000"]
    pool.close.assert_called_once()


@pytest.mark.parametrize(
    "body", [{"query": "  "}, {"query": "q", "top_k": 0}, {"query": "q", "top_k": 21}]
)
def test_retrieve_rejects_invalid_requests(body: dict[str, object]) -> None:
    app = create_app(lambda: LocalEmbedder(lambda _: [1.0]), make_pool)

    with TestClient(app) as client:
        response = client.post("/retrieve", json=body)

    assert response.status_code == 422


def test_retrieve_reports_database_failure() -> None:
    pool = make_pool()
    pool.connection.side_effect = psycopg.OperationalError("down")
    app = create_app(lambda: LocalEmbedder(lambda _: [1.0]), lambda: pool)

    with TestClient(app) as client:
        response = client.post("/retrieve", json={"query": "question"})

    assert response.status_code == 503


def test_embedder_formats_a_vector_literal() -> None:
    embedder = LocalEmbedder(lambda _: [0.5, -1.0])

    literal = embedder.embed("question")

    assert literal == "[0.5,-1.0]"
