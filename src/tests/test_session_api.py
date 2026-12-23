"""Tests for sessions in the API, with every external service mocked."""

from collections.abc import Iterator
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.answer import Answer
from app.generator import GenerationError
from app.main import create_app
from app.session_store import MAX_TURNS, Session, Turn
from tests.auth_helpers import AUTH_HEADERS

TURN = Turn("first", Answer("a", (), True))


@pytest.fixture
def store() -> MagicMock:
    """A session store holding one earlier turn."""
    mock = MagicMock()
    mock.open.return_value = Session(uuid4(), (TURN,))
    return mock


@pytest.fixture
def embedder() -> MagicMock:
    """A mocked query embedder."""
    return MagicMock()


@pytest.fixture
def generator() -> MagicMock:
    """A model that rewrites to "standalone" and answers "yes"."""
    mock = MagicMock()
    mock.generate.side_effect = lambda system, _: (
        "standalone" if system.startswith("Rewrite") else "yes"
    )
    mock.stream.return_value = iter(["yes"])
    return mock


@pytest.fixture
def client(
    monkeypatch: pytest.MonkeyPatch,
    store: MagicMock,
    embedder: MagicMock,
    generator: MagicMock,
) -> Iterator[TestClient]:
    """A signed-in client over mocked retrieval and generation."""
    passage = MagicMock(unit_id="u", url="url", text="body")
    monkeypatch.setattr("app.main.retrieve", lambda *_: [])
    monkeypatch.setattr("app.main.expand", lambda *_: [passage])
    app = create_app(lambda: embedder, MagicMock, lambda: generator, lambda: store)
    with TestClient(app, headers=AUTH_HEADERS) as test_client:
        yield test_client


@pytest.mark.parametrize("path", ["/ask", "/ask/stream"])
def test_follow_up_is_searched_and_saved(
    client: TestClient, store: MagicMock, embedder: MagicMock, path: str
) -> None:
    response = client.post(path, json={"query": "next"})

    assert response.status_code == 200
    embedder.embed.assert_called_once_with("standalone")
    assert store.add_turn.call_args.args[1] == Turn("next", Answer("yes", (), True))


def test_failed_rewrite_falls_back_to_previous_question(
    client: TestClient, embedder: MagicMock, generator: MagicMock
) -> None:
    generator.generate.side_effect = GenerationError("down")

    response = client.post("/ask/stream", json={"query": "next"})

    assert response.status_code == 200
    embedder.embed.assert_called_once_with("first\nnext")


@pytest.mark.parametrize("path", ["/ask", "/ask/stream"])
def test_full_session_is_rejected_before_paid_calls(
    client: TestClient, store: MagicMock, embedder: MagicMock, path: str
) -> None:
    store.open.return_value = Session(uuid4(), (TURN,) * MAX_TURNS)

    response = client.post(path, json={"query": "next"})

    assert response.status_code == 409
    embedder.embed.assert_not_called()


def test_get_session_returns_turns_and_limit(client: TestClient) -> None:
    body = client.get("/session").json()

    assert body["max_turns"] == MAX_TURNS
    assert [turn["question"] for turn in body["turns"]] == ["first"]


def test_delete_session(client: TestClient, store: MagicMock) -> None:
    response = client.delete("/session")

    assert response.status_code == 204
    store.delete.assert_called_once()


@pytest.mark.parametrize("method", ["GET", "DELETE"])
def test_session_requires_sign_in(
    client: TestClient, store: MagicMock, method: str
) -> None:
    del client.headers["Authorization"]

    response = client.request(method, "/session")

    assert response.status_code == 401
    store.open.assert_not_called()
    store.delete.assert_not_called()
