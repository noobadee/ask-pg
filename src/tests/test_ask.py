"""Tests for the /ask endpoint."""

from collections.abc import Iterator, Sequence
from typing import NoReturn
from unittest.mock import MagicMock

import psycopg
import pytest
from fastapi.testclient import TestClient

from app.generator import GenerationError, TextGenerator
from app.main import create_app
from app.prompt import NO_ANSWER_MESSAGE
from retrieval.retrieve.expand import Passage
from retrieval.retrieve.retriever import RetrieverConfig
from tests.auth_helpers import AUTH_HEADERS


class FakeEmbedder:
    """A QueryEmbedder that returns a fixed vector literal."""

    def embed(self, query: str) -> str:
        return "[0.0]"


class FakeGenerator:
    """A TextGenerator that returns a canned response and records calls."""

    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.response

    def stream(self, system: str, user: str) -> Iterator[str]:
        yield self.response


class FailingGenerator:
    """A TextGenerator whose requests always fail."""

    def generate(self, system: str, user: str) -> str:
        raise GenerationError("provider down")

    def stream(self, system: str, user: str) -> Iterator[str]:
        raise GenerationError("provider down")


def make_passage(number: int) -> Passage:
    """Build a passage whose fields encode its number."""
    return Passage(
        unit_id=f"unit-{number}",
        url=f"https://example.invalid/{number}",
        chunk_ids=(f"unit-{number}:000",),
        text=f"body {number}",
        token_count=10,
    )


def build_client(
    monkeypatch: pytest.MonkeyPatch,
    generator: TextGenerator,
    passages: Sequence[Passage],
) -> TestClient:
    """Create a test client with retrieval and expansion stubbed out."""
    monkeypatch.setattr(
        "app.main.retrieve", lambda connection, vector, query, config: []
    )
    monkeypatch.setattr("app.main.expand", lambda connection, hits: passages)
    app = create_app(
        load_embedder=FakeEmbedder,
        connect=MagicMock,
        load_generator=lambda: generator,
    )
    return TestClient(app, headers=AUTH_HEADERS)


def test_ask_returns_answer_and_cited_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generator = FakeGenerator("Use X [2].")
    passages = [make_passage(1), make_passage(2)]

    with build_client(monkeypatch, generator, passages) as client:
        response = client.post("/ask", json={"query": "How do I X?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Use X [2].",
        "answered": True,
        "sources": [{"number": 2, "url": "https://example.invalid/2"}],
    }


def test_ask_without_passages_skips_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generator = FakeGenerator("unused")

    with build_client(monkeypatch, generator, []) as client:
        response = client.post("/ask", json={"query": "How do I X?"})

    assert response.status_code == 200
    assert response.json()["answer"] == NO_ANSWER_MESSAGE
    assert response.json()["answered"] is False
    assert generator.calls == []


def test_ask_passes_retrieval_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    configs: list[RetrieverConfig] = []

    def capture(
        connection: object, vector: str, query: str, config: RetrieverConfig
    ) -> list[object]:
        configs.append(config)
        return []

    with build_client(
        monkeypatch, FakeGenerator("A [1]."), [make_passage(1)]
    ) as client:
        monkeypatch.setattr("app.main.retrieve", capture)
        client.post("/ask", json={"query": "q", "top_k": 3, "use_keywords": True})

    assert configs[0].top_k == 3
    assert configs[0].use_keywords is True


def test_generation_failure_returns_502(monkeypatch: pytest.MonkeyPatch) -> None:
    with build_client(monkeypatch, FailingGenerator(), [make_passage(1)]) as client:
        response = client.post("/ask", json={"query": "How do I X?"})

    assert response.status_code == 502
    assert response.json() == {"detail": "answer generation failed"}


def test_database_failure_returns_503(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing_retrieve(*args: object) -> NoReturn:
        raise psycopg.OperationalError("down")

    with build_client(monkeypatch, FakeGenerator("A [1]."), []) as client:
        monkeypatch.setattr("app.main.retrieve", failing_retrieve)
        response = client.post("/ask", json={"query": "How do I X?"})

    assert response.status_code == 503


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_query_is_rejected(monkeypatch: pytest.MonkeyPatch, query: str) -> None:
    with build_client(monkeypatch, FakeGenerator("unused"), []) as client:
        response = client.post("/ask", json={"query": query})

    assert response.status_code == 422
