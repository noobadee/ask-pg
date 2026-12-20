"""Run retrieval for evaluation cases and save the per-case results."""

import json
from collections.abc import Callable, Sequence
from pathlib import Path

from evaluation.cases import EvalCase
from evaluation.retrieval_metrics import DEFAULT_KS, CaseScore, score_case

Search = Callable[[str], Sequence[str]]
"""Maps a question to the URLs of the returned passages, best first."""


def run_retrieval(
    cases: Sequence[EvalCase],
    search: Search,
    ks: tuple[int, ...] = DEFAULT_KS,
) -> list[CaseScore]:
    """Search for every case that expects retrieval and score the results.

    Cases that expect an abstention, a refusal or a clarifying question, and
    cases without gold sources, are skipped: they are judged on behavior.

    Args:
        cases: The evaluation cases.
        search: Function returning passage URLs for a question.
        ks: Cutoffs to score at.

    Returns:
        One score per scored case, in the order of `cases`.
    """
    return [
        score_case(case.id, case.gold_sources, search(case.question), ks)
        for case in cases
        if case.expects_retrieval
    ]


def write_scores(path: Path, scores: Sequence[CaseScore]) -> None:
    """Write per-case results as JSON lines, for comparing runs later.

    Args:
        path: Output file. Parent directories are created.
        scores: The per-case scores.

    Raises:
        OSError: If the file cannot be written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for score in scores:
            record = {
                "case_id": score.case_id,
                "first_gold_rank": score.first_gold_rank,
                "reciprocal_rank": score.reciprocal_rank,
                "ranked_pages": list(score.ranked_pages),
            }
            handle.write(json.dumps(record) + "\n")
