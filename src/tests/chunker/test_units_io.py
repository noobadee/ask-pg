"""Tests for chunker.models and chunker.units_io."""

import json
from pathlib import Path

import pytest
from ingest.chunker.models import Unit, citation_url, unit_from_record
from ingest.chunker.units_io import iter_units, load_units, select_units

RECORD: dict[str, object] = {
    "id": "sql-vacuum",
    "url": "https://www.postgresql.org/docs/18/sql-vacuum.html",
    "doc_type": "sql_command",
    "breadcrumb": "SQL Commands > VACUUM",
    "parent_id": "sql-commands",
    "markdown": "# VACUUM",
    "title": "VACUUM",
    "command_names": ["VACUUM"],
    "xrefs": ["sql-analyze"],
}


def make_unit(unit_id: str, doc_type: str) -> Unit:
    """Build a minimal Unit."""
    return Unit(unit_id, f"https://x/{unit_id}", doc_type, "B", None, "")


def test_unit_from_record_maps_fields_and_ignores_extras() -> None:
    unit = unit_from_record(RECORD)

    assert unit.id == "sql-vacuum"
    assert unit.parent_id == "sql-commands"
    assert unit.command_names == ("VACUUM",)
    assert unit.title == "VACUUM"


def test_unit_from_record_defaults_for_optional_fields() -> None:
    record = {
        k: v
        for k, v in RECORD.items()
        if k not in {"parent_id", "command_names", "title"}
    }

    unit = unit_from_record(record)

    assert unit.parent_id is None
    assert unit.command_names == ()
    assert unit.title == ""


def test_unit_from_record_missing_required_field_raises() -> None:
    record = {k: v for k, v in RECORD.items() if k != "markdown"}

    with pytest.raises(ValueError, match="'markdown'"):
        unit_from_record(record)


def test_citation_url_omits_fragment_for_the_unit_itself() -> None:
    assert citation_url("https://x/p.html", "p", "p") == "https://x/p.html"
    assert citation_url("https://x/p.html", "guc-a", "p") == "https://x/p.html#guc-a"


def test_iter_units_skips_blank_lines() -> None:
    lines = [json.dumps(RECORD), "", "  \n", json.dumps({**RECORD, "id": "b"})]

    units = list(iter_units(lines))

    assert [u.id for u in units] == ["sql-vacuum", "b"]


def test_iter_units_reports_line_number_for_invalid_json() -> None:
    lines = [json.dumps(RECORD), "{not json"]

    with pytest.raises(ValueError, match="units line 2"):
        list(iter_units(lines))


def test_iter_units_rejects_non_object_lines() -> None:
    with pytest.raises(ValueError, match="units line 1: line is not a JSON object"):
        list(iter_units(["[1, 2]"]))


def test_iter_units_reports_missing_field_with_line_number() -> None:
    with pytest.raises(ValueError, match="units line 1: .*'url'"):
        list(iter_units([json.dumps({"id": "a"})]))


def test_load_units_reads_file(tmp_path: Path) -> None:
    path = tmp_path / "units.jsonl"
    path.write_text(json.dumps(RECORD) + "\n", encoding="utf-8")

    units = load_units(path)

    assert [u.id for u in units] == ["sql-vacuum"]


def test_load_units_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_units(tmp_path / "absent.jsonl")


def test_select_units_filters_by_doc_type_and_ids() -> None:
    units = [
        make_unit("a", "admin"),
        make_unit("b", "admin"),
        make_unit("c", "contrib"),
    ]

    by_type = list(select_units(units, doc_types=frozenset({"admin"})))
    by_both = list(select_units(units, frozenset({"admin"}), frozenset({"b", "c"})))
    unfiltered = list(select_units(units))

    assert [u.id for u in by_type] == ["a", "b"]
    assert [u.id for u in by_both] == ["b"]
    assert unfiltered == units
