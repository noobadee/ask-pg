"""Tests for app.embedders."""

import pytest

from app.embedders import load_query_embedder, load_query_embedder_from_env


class FakeEmbedder:
    """Stand-in embedder that remembers where it came from."""

    def __init__(self, origin: str) -> None:
        self.origin = origin

    def embed(self, query: str) -> str:
        return "[0.0]"


@pytest.fixture(autouse=True)
def fake_loaders(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace both real loaders so no model or network is touched."""
    monkeypatch.setattr(
        "app.embedder.load_local_embedder", lambda: FakeEmbedder("local")
    )
    monkeypatch.setattr(
        "app.cloudflare_embedder.load_cloudflare_embedder",
        lambda: FakeEmbedder("cloudflare"),
    )


@pytest.mark.parametrize("kind", ["local", "cloudflare"])
def test_load_query_embedder_picks_the_kind(kind: str) -> None:
    # Act
    embedder = load_query_embedder(kind)

    # Assert
    assert isinstance(embedder, FakeEmbedder)
    assert embedder.origin == kind


def test_load_query_embedder_rejects_unknown_kind() -> None:
    with pytest.raises(ValueError, match="Unknown embedder 'remote'"):
        load_query_embedder("remote")


@pytest.mark.parametrize(
    ("env", "origin"),
    [
        ({}, "local"),
        ({"EMBEDDER": "  "}, "local"),
        ({"EMBEDDER": "local"}, "local"),
        ({"EMBEDDER": " cloudflare "}, "cloudflare"),
    ],
)
def test_from_env_reads_variable(env: dict[str, str], origin: str) -> None:
    # Act
    embedder = load_query_embedder_from_env(env)

    # Assert
    assert isinstance(embedder, FakeEmbedder)
    assert embedder.origin == origin


def test_from_env_rejects_unknown_kind() -> None:
    with pytest.raises(ValueError, match="Unknown embedder"):
        load_query_embedder_from_env({"EMBEDDER": "openai"})
