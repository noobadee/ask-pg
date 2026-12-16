"""Tests for vector search. The database and the model are mocked."""

import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from ingest.vector_store import search as module


def test_search_returns_hits_in_order() -> None:
    connection = MagicMock()
    connection.execute.return_value.fetchall.return_value = [("a:000", "admin", 0.9)]

    hits = module.search(connection, "[1]", 3, ("release_notes",))

    assert hits == [module.Hit("a:000", "admin", 0.9)]
    assert connection.execute.call_args.args[1] == {
        "vector": "[1]",
        "top_k": 3,
        "excluded": ["release_notes"],
    }


def test_embed_queries_returns_vector_literals() -> None:
    encoder = MagicMock()
    encoder.encode_queries.return_value = np.array([[0.5, 0.25]], dtype=np.float32)
    package = MagicMock()
    package.QwenEncoder.load.return_value = encoder
    names = (
        "ingest.embedder",
        "ingest.embedder.encoder",
        "ingest.embedder.queries",
        "ingest.embedder.store",
    )

    with patch.dict(sys.modules, dict.fromkeys(names, package)):
        results = module.embed_queries(["q"], 1)

    assert results[0][0] == "[0.5,0.25]"


def test_main_prints_hits(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["search", "--query", "vacuum"])
    hit = module.Hit("a:000", "admin", 0.9)

    with (
        patch.object(module, "embed_queries", return_value=[("[1]", 0.5)]),
        patch.object(module, "connection_settings", return_value={}),
        patch.object(module.psycopg, "connect"),
        patch.object(module, "search", return_value=[hit]),
    ):
        module.main()

    assert "1. 0.900 a:000 (admin)" in capsys.readouterr().out
