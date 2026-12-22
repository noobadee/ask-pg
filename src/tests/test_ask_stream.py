"""Tests for the /ask/stream endpoint."""

import json
from collections.abc import Iterator, Sequence
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.generator import GenerationError, TextGenerator
from app.main import create_app
from app.prompt import NO_ANSWER_MESSAGE
from retrieval.retrieve.expand import Passage
from tests.auth_helpers import AUTH_HEADERS


class FakeEmbedder:
    """A QueryEmbedder that returns a fixed vector literal."""

    def embed(self, query: str) -> str:
        return "[0.0]"


class ChunkGenerator:
    """A TextGenerator that streams fixed chunks and counts stream calls."""

    def __init__(self, chunks: Sequence[str]) -> None:
        self.chunks = chunks
        self.stream_calls = 0

    def generate(self, system: str, user: str) -> str:
        return "".join(self.chunks)

    def stream(self, system: str, user: str) -> Iterator[str]:
        self.stream_calls += 1
        yield from self.chunks


class FailingGenerator:
    """A TextGenerator that fails before producing any text."""

    def generate(self, system: str, user: str) -> str:
        raise GenerationError("provider down")

    def stream(self, system: str, user: str) -> Iterator[str]:
        raise GenerationError("provider down")


class BrokenStreamGenerator:
    """A TextGenerator that fails after producing some text."""

    def generate(self, system: str, user: str) -> str:
        raise GenerationError("provider down")

    def stream(self, system: str, user: str) -> Iterator[str]:
        yield "Partial "
        raise GenerationError("cut off")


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


def parse_events(body: str) -> list[tuple[str, dict[str, object]]]:
    """Parse a server-sent event body into (event, payload) pairs."""
    events: list[tuple[str, dict[str, object]]] = []
    for block in body.strip().split("\n\n"):
        event_line, data_line = block.split("\n")
        events.append(
            (
                event_line.removeprefix("event: "),
                json.loads(data_line.removeprefix("data: ")),
            )
        )
    return events


def test_stream_sends_deltas_then_done(monkeypatch: pytest.MonkeyPatch) -> None:
    generator = ChunkGenerator(["Use ", "X [2]."])
    passages = [make_passage(1), make_passage(2)]

    with build_client(monkeypatch, generator, passages) as client:
        response = client.post("/ask/stream", json={"query": "How do I X?"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert parse_events(response.text) == [
        ("delta", {"text": "Use "}),
        ("delta", {"text": "X [2]."}),
        (
            "done",
            {
                "answer": "Use X [2].",
                "answered": True,
                "sources": [{"number": 2, "url": "https://example.invalid/2"}],
            },
        ),
    ]


def test_stream_without_passages_skips_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generator = ChunkGenerator(["unused"])

    with build_client(monkeypatch, generator, []) as client:
        response = client.post("/ask/stream", json={"query": "How do I X?"})

    events = parse_events(response.text)
    assert events[0] == ("delta", {"text": NO_ANSWER_MESSAGE})
    assert events[1][1]["answered"] is False
    assert generator.stream_calls == 0


def test_failure_before_first_token_returns_502(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with build_client(monkeypatch, FailingGenerator(), [make_passage(1)]) as client:
        response = client.post("/ask/stream", json={"query": "How do I X?"})

    assert response.status_code == 502
    assert response.json() == {"detail": "answer generation failed"}


def test_failure_mid_stream_becomes_an_error_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with build_client(
        monkeypatch, BrokenStreamGenerator(), [make_passage(1)]
    ) as client:
        response = client.post("/ask/stream", json={"query": "How do I X?"})

    assert response.status_code == 200
    assert parse_events(response.text) == [
        ("delta", {"text": "Partial "}),
        ("error", {"detail": "answer generation failed"}),
    ]


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_query_is_rejected(monkeypatch: pytest.MonkeyPatch, query: str) -> None:
    with build_client(monkeypatch, ChunkGenerator(["unused"]), []) as client:
        response = client.post("/ask/stream", json={"query": query})

    assert response.status_code == 422
