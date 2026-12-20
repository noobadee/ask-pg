"""Compare two saved retrieval runs case by case.

Usage:
    uv run python -m evaluation.retrieval_compare BASELINE.jsonl CANDIDATE.jsonl
"""

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class Change(StrEnum):
    """How a case moved between two runs."""

    GAINED = "gained"
    LOST = "lost"
    IMPROVED = "improved"
    WORSE = "worse"
    SAME = "same"


@dataclass(frozen=True)
class CaseChange:
    """The movement of one case between two runs.

    Attributes:
        case_id: The eval case id.
        kind: The kind of change.
        before: First gold page rank in the baseline, None if missed.
        after: First gold page rank in the candidate, None if missed.
    """

    case_id: str
    kind: Change
    before: int | None
    after: int | None


def read_ranks(path: Path) -> dict[str, int | None]:
    """Read the first gold page rank of each case from a saved run.

    Args:
        path: A JSONL file written by `write_scores`.

    Returns:
        Case id to first gold page rank (None if no gold page was returned).

    Raises:
        ValueError: If a line is not valid JSON or lacks the expected fields.
        OSError: If the file cannot be read.
    """
    ranks: dict[str, int | None] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path} line {line_number}: invalid JSON") from error
            case_id = record.get("case_id") if isinstance(record, dict) else None
            rank = record.get("first_gold_rank") if isinstance(record, dict) else None
            has_rank_field = isinstance(record, dict) and "first_gold_rank" in record
            rank_is_valid = rank is None or (
                isinstance(rank, int) and not isinstance(rank, bool)
            )
            if not (isinstance(case_id, str) and has_rank_field and rank_is_valid):
                raise ValueError(
                    f"{path} line {line_number}: needs case_id and first_gold_rank"
                )
            ranks[case_id] = rank
    return ranks


def classify(before: int | None, after: int | None) -> Change:
    """Classify the move of one case.

    Args:
        before: First gold page rank in the baseline, None if missed.
        after: First gold page rank in the candidate, None if missed.

    Returns:
        The kind of change. A lower rank number is better.
    """
    if before == after:
        return Change.SAME
    if before is None:
        return Change.GAINED
    if after is None:
        return Change.LOST
    return Change.IMPROVED if after < before else Change.WORSE


def compare_runs(
    baseline: Mapping[str, int | None], candidate: Mapping[str, int | None]
) -> list[CaseChange]:
    """Compare the cases present in both runs.

    Args:
        baseline: Ranks from the baseline run.
        candidate: Ranks from the candidate run.

    Returns:
        One change per shared case, in baseline order.
    """
    return [
        CaseChange(
            case_id=case_id,
            kind=classify(before, candidate[case_id]),
            before=before,
            after=candidate[case_id],
        )
        for case_id, before in baseline.items()
        if case_id in candidate
    ]


def _rank_text(rank: int | None) -> str:
    return "miss" if rank is None else str(rank)


def format_comparison(
    changes: Sequence[CaseChange],
    only_in_baseline: Sequence[str] = (),
    only_in_candidate: Sequence[str] = (),
) -> str:
    """Format the comparison as text.

    Args:
        changes: Per-case changes from `compare_runs`.
        only_in_baseline: Case ids that the candidate run did not score.
        only_in_candidate: Case ids that the baseline run did not score.

    Returns:
        A count line, one line per changed case, and a note about cases that
        are present in only one run.
    """
    counts = {kind: sum(c.kind is kind for c in changes) for kind in Change}
    lines = [
        f"{len(changes)} shared cases: "
        + ", ".join(f"{counts[kind]} {kind.value}" for kind in Change)
    ]
    lines += [
        f"{change.kind.value}: {change.case_id} "
        f"({_rank_text(change.before)} -> {_rank_text(change.after)})"
        for change in changes
        if change.kind is not Change.SAME
    ]
    if only_in_baseline:
        lines.append(f"only in baseline: {', '.join(only_in_baseline)}")
    if only_in_candidate:
        lines.append(f"only in candidate: {', '.join(only_in_candidate)}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Compare two saved runs and print the differences.

    Args:
        argv: Arguments without the program name. Defaults to sys.argv.

    Returns:
        Process exit code: 0 on success, 1 if a file cannot be read.
    """
    parser = argparse.ArgumentParser(description="Compare two retrieval runs.")
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args(argv)
    try:
        baseline = read_ranks(args.baseline)
        candidate = read_ranks(args.candidate)
    except (ValueError, OSError) as error:
        print(f"Comparison failed: {error}")
        return 1
    print(
        format_comparison(
            compare_runs(baseline, candidate),
            only_in_baseline=[c for c in baseline if c not in candidate],
            only_in_candidate=[c for c in candidate if c not in baseline],
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
