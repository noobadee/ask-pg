"""Tests for page-level retrieval metrics and their report formatting."""

import pytest

from evaluation.retrieval_metrics import (
    normalize_url,
    score_case,
    summarize,
    summarize_by,
    unique_pages,
)
from evaluation.retrieval_report import (
    format_late_hits,
    format_misses,
    format_summary_table,
)

BASE = "https://www.postgresql.org/docs/18/"
VACUUM = f"{BASE}sql-vacuum.html"
ROUTINE = f"{BASE}routine-vacuuming.html"
OTHER = f"{BASE}sql-analyze.html"


def test_normalize_url_drops_fragment_query_and_trailing_slash() -> None:
    assert normalize_url(f"{VACUUM}#NOTES") == VACUUM
    assert normalize_url(f"{VACUUM}?x=1") == VACUUM
    assert normalize_url("HTTPS://WWW.PostgreSQL.org/docs/18/a.html/") == (
        f"{BASE}a.html"
    )


def test_unique_pages_merges_passages_from_the_same_page() -> None:
    urls = [f"{VACUUM}#a", OTHER, f"{VACUUM}#b", ROUTINE]

    assert unique_pages(urls) == (VACUUM, OTHER, ROUTINE)


def test_score_case_first_result_is_gold() -> None:
    score = score_case("R01", [VACUUM], [VACUUM, OTHER], ks=(1, 3))

    assert score.first_gold_rank == 1
    assert score.hits == (True, True)
    assert score.recalls == (1.0, 1.0)
    assert score.reciprocal_rank == 1.0


def test_score_case_gold_at_rank_three() -> None:
    score = score_case("R02", [VACUUM], [OTHER, ROUTINE, VACUUM], ks=(1, 3))

    assert score.first_gold_rank == 3
    assert score.hits == (False, True)
    assert score.reciprocal_rank == pytest.approx(1 / 3)


def test_score_case_rank_counts_pages_not_passages() -> None:
    returned = [OTHER, f"{OTHER}#x", f"{OTHER}#y", VACUUM]

    score = score_case("R03", [VACUUM], returned, ks=(2,))

    assert score.first_gold_rank == 2
    assert score.hits == (True,)


def test_score_case_partial_recall() -> None:
    score = score_case("R04", [VACUUM, ROUTINE], [VACUUM, OTHER], ks=(1, 5))

    assert score.recalls == (0.5, 0.5)
    assert score.hits == (True, True)


def test_score_case_complete_miss() -> None:
    score = score_case("R05", [VACUUM], [OTHER], ks=(1, 5))

    assert score.first_gold_rank is None
    assert score.hits == (False, False)
    assert score.recalls == (0.0, 0.0)
    assert score.reciprocal_rank == 0.0


def test_score_case_rejects_empty_gold_and_bad_ks() -> None:
    with pytest.raises(ValueError, match="no gold sources"):
        score_case("A06", [], [VACUUM])
    with pytest.raises(ValueError, match="ks must be"):
        score_case("R01", [VACUUM], [VACUUM], ks=(0,))
    with pytest.raises(ValueError, match="ks must be"):
        score_case("R01", [VACUUM], [VACUUM], ks=())


def test_summarize_averages_scores() -> None:
    scores = [
        score_case("R01", [VACUUM], [VACUUM], ks=(1, 3)),
        score_case("R02", [VACUUM], [OTHER, VACUUM], ks=(1, 3)),
        score_case("R03", [VACUUM], [OTHER], ks=(1, 3)),
        score_case("R04", [VACUUM, ROUTINE], [VACUUM], ks=(1, 3)),
    ]

    summary = summarize(scores)

    assert summary.count == 4
    assert summary.hit_rate == (0.5, 0.75)
    assert summary.recall == (0.375, 0.5 * 0.5 + 0.5 * 0.25 + 0.25)
    assert summary.mrr == pytest.approx((1 + 0.5 + 0 + 1) / 4)


def test_summarize_rejects_empty_and_mixed_cutoffs() -> None:
    with pytest.raises(ValueError, match="empty"):
        summarize([])
    mixed = [
        score_case("R01", [VACUUM], [VACUUM], ks=(1,)),
        score_case("R02", [VACUUM], [VACUUM], ks=(3,)),
    ]
    with pytest.raises(ValueError, match="same cutoffs"):
        summarize(mixed)


def test_summarize_by_groups_in_name_order() -> None:
    scores = [
        score_case("R01", [VACUUM], [VACUUM], ks=(1,)),
        score_case("S01", [VACUUM], [OTHER], ks=(1,)),
        score_case("R02", [VACUUM], [OTHER], ks=(1,)),
    ]
    labels = {"R01": "real", "R02": "real", "S01": "synthetic"}

    grouped = summarize_by(scores, labels)

    assert list(grouped) == ["real", "synthetic"]
    assert grouped["real"].count == 2
    assert grouped["real"].hit_rate == (0.5,)
    assert grouped["synthetic"].hit_rate == (0.0,)


def test_format_summary_table_has_header_and_rows() -> None:
    scores = [score_case("R01", [VACUUM], [VACUUM], ks=(1, 3))]
    table = format_summary_table({"all": summarize(scores)})

    lines = table.splitlines()

    assert len(lines) == 2
    assert lines[0].split() == [
        "group",
        "n",
        "hit@1",
        "hit@3",
        "recall@1",
        "recall@3",
        "mrr",
    ]
    assert lines[1].split() == ["all", "1", "1.00", "1.00", "1.00", "1.00", "1.00"]


def test_format_summary_table_rejects_empty() -> None:
    with pytest.raises(ValueError, match="no rows"):
        format_summary_table({})


def test_format_misses_lists_only_complete_misses() -> None:
    scores = [
        score_case("R01", [VACUUM], [VACUUM], ks=(1,)),
        score_case("R02", [VACUUM, ROUTINE], [OTHER], ks=(1,)),
    ]
    gold = {"R01": [VACUUM], "R02": [VACUUM, ROUTINE]}

    text = format_misses(scores, gold)

    assert "R02: no gold page returned" in text
    assert "R01" not in text
    assert f"gold: {ROUTINE}" in text
    assert f"got:  {OTHER}" in text


def test_format_misses_without_misses() -> None:
    scores = [score_case("R01", [VACUUM], [VACUUM], ks=(1,))]

    assert format_misses(scores, {"R01": [VACUUM]}) == "No complete misses."


def test_format_late_hits_lists_only_found_but_not_first() -> None:
    scores = [
        score_case("R01", [VACUUM], [VACUUM], ks=(1,)),
        score_case("R02", [VACUUM], [OTHER, VACUUM], ks=(1,)),
        score_case("R03", [VACUUM], [OTHER], ks=(1,)),
    ]

    assert format_late_hits(scores) == "R02: first gold page at rank 2"


def test_format_late_hits_when_all_first() -> None:
    scores = [score_case("R01", [VACUUM], [VACUUM], ks=(1,))]

    assert format_late_hits(scores) == "Every found gold page was ranked first."
