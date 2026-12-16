"""Tests for hybrid search. The database and the model are mocked."""

import sys
from unittest.mock import MagicMock, patch

import pytest

from ingest.vector_store import hybrid as module


def test_identifiers_keeps_settings_and_options() -> None:
    result = module.identifiers("Does pg_dump --no-owner change work_mem on re-run?")

    assert result == "pg_dump --no-owner work_mem"


def test_hybrid_search_maps_rows_and_excludes_by_default() -> None:
    connection = MagicMock()
    connection.execute.return_value.fetchall.return_value = [
        ("a:000", 0.03, 1, None, "t")
    ]

    hits = module.hybrid_search(connection, "[1]", "work_mem", 5)

    assert hits == [module.FusedHit("a:000", 0.03, 1, None, "t")]
    params = connection.execute.call_args.args[1]
    assert params["excluded"] == ["release_notes", "bibliography"]
    assert params["identifiers"] == "work_mem"


def test_literal_rank_ignores_case() -> None:
    hits = [
        module.FusedHit("a", 1, 1, 1, "none"),
        module.FusedHit("b", 1, 2, 2, "MVCC"),
    ]

    assert module.literal_rank(hits, "mvcc") == 2
    assert module.literal_rank(hits, "absent") is None


def test_main_reports_both_rankings(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["hybrid"])
    smoke = MagicMock()
    smoke.DEFAULT_PROBES = (MagicMock(query="q", literal="mvcc"),)
    hit = module.FusedHit("a:000", 0.03, 1, 1, "MVCC")

    with (
        patch.dict(sys.modules, {"ingest.embedder.smoke": smoke}),
        patch.object(module, "embed_queries", return_value=[("[1]", 0.1)]),
        patch.object(module, "connection_settings", return_value={}),
        patch.object(module.psycopg, "connect"),
        patch.object(module, "hybrid_search", return_value=[hit]),
    ):
        module.main()

    assert "vector rank 1, hybrid rank 1" in capsys.readouterr().out
