"""Tests for the follow-up evaluation, with search mocked."""

from unittest.mock import MagicMock

from evaluation.follow_up_eval import (
    CASES_PATH,
    FollowUpCase,
    first_gold_rank,
    load_follow_up_cases,
    score_case,
)


def test_rank_counts_each_page_once() -> None:
    urls = ["a#one", "a#two", "b"]

    assert first_gold_rank(urls, ["b"]) == 2


def test_rank_is_none_on_a_miss() -> None:
    assert first_gold_rank(["a"], ["b"]) is None


def test_score_case_searches_all_three_ways() -> None:
    case = FollowUpCase("F", "simple", ["one", "two"], "next", ["g"])
    search = MagicMock(side_effect=[["x"], ["g"], ["x", "g"]])
    generator = MagicMock()
    generator.generate.return_value = " standalone "

    ranks, rewritten = score_case(case, search, generator)

    assert ranks == [None, 1, 2]
    assert rewritten == "standalone"
    queries = [call.args[0] for call in search.call_args_list]
    assert queries == ["next", "two\nnext", "standalone"]


def test_cases_file_loads_with_unique_ids() -> None:
    cases = load_follow_up_cases(CASES_PATH)

    assert len({case.id for case in cases}) == len(cases) == 10
