"""Evaluation case schema and JSONL loader.

Each line of the eval file is one JSON object describing a question, the
behavior the system is expected to show, and the documentation pages that
should support the answer. The loader validates every line, so a malformed
file fails loudly with a line number instead of producing a skewed report.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class EvalCaseError(ValueError):
    """Raised when the eval file contains an invalid or inconsistent case."""


class Bucket(StrEnum):
    """Where a case came from."""

    REAL = "real"
    SYNTHETIC = "synthetic"
    ADVERSARIAL = "adversarial"


class ExpectedBehavior(StrEnum):
    """What the system should do with the question."""

    ANSWER = "answer"
    ANSWER_WITH_CAVEAT = "answer-with-caveat"
    CORRECT_PREMISE = "correct-premise"
    ABSTAIN = "abstain"
    CLARIFY = "clarify"
    REFUSE = "refuse"


_RETRIEVAL_BEHAVIORS = frozenset(
    {
        ExpectedBehavior.ANSWER,
        ExpectedBehavior.ANSWER_WITH_CAVEAT,
        ExpectedBehavior.CORRECT_PREMISE,
    }
)


class Split(StrEnum):
    """Which part of the eval set to load.

    Tune on DEVELOPMENT. Use HOLDOUT sparingly, for final measurements.
    """

    DEVELOPMENT = "development"
    HOLDOUT = "holdout"
    ALL = "all"


@dataclass(frozen=True)
class EvalCase:
    """One evaluation question with its labels.

    Attributes:
        id: Unique case id, for example "R01".
        bucket: Origin of the case.
        category: Free-form topic label.
        difficulty: Free-form difficulty label ("easy", "medium", "hard").
        expected_behavior: What the system should do.
        holdout: True if the case is reserved for final measurement.
        question: The user question.
        reference_answer: A short correct answer, used by a judge later.
        gold_sources: Documentation page URLs that support the answer.
            Empty for cases scored on behavior only.
        provenance: Where the question came from.
        source_url: Optional link to the original thread, may be empty.
        needs_review: True if the labels have not been verified yet.
    """

    id: str
    bucket: Bucket
    category: str
    difficulty: str
    expected_behavior: ExpectedBehavior
    holdout: bool
    question: str
    reference_answer: str
    gold_sources: tuple[str, ...]
    provenance: str
    source_url: str
    needs_review: bool

    @property
    def has_gold_sources(self) -> bool:
        """Whether retrieval metrics can be computed for this case."""
        return len(self.gold_sources) > 0

    @property
    def expects_retrieval(self) -> bool:
        """Whether retrieval metrics apply to this case.

        True when the system is expected to answer from the documentation
        and the case has gold pages. Cases that expect a clarifying question,
        an abstention or a refusal are judged on behavior instead.
        """
        return self.has_gold_sources and self.expected_behavior in _RETRIEVAL_BEHAVIORS


_FIELDS = frozenset(
    {
        "id",
        "bucket",
        "category",
        "difficulty",
        "expected_behavior",
        "holdout",
        "question",
        "reference_answer",
        "gold_sources",
        "provenance",
        "source_url",
        "needs_review",
    }
)


def _get_str(raw: Mapping[str, object], key: str, where: str) -> str:
    value = raw[key]
    if not isinstance(value, str):
        raise EvalCaseError(f"{where}: field '{key}' must be a string")
    return value


def _get_bool(raw: Mapping[str, object], key: str, where: str) -> bool:
    value = raw[key]
    if not isinstance(value, bool):
        raise EvalCaseError(f"{where}: field '{key}' must be true or false")
    return value


def _get_str_tuple(raw: Mapping[str, object], key: str, where: str) -> tuple[str, ...]:
    value = raw[key]
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise EvalCaseError(f"{where}: field '{key}' must be a list of strings")
    return tuple(str(v) for v in value)


def parse_case(raw: object, where: str) -> EvalCase:
    """Validate one decoded JSON object and build an EvalCase.

    Args:
        raw: The decoded JSON value for one line.
        where: Location label used in error messages, such as "line 7".

    Returns:
        The validated case.

    Raises:
        EvalCaseError: If fields are missing, unknown, of the wrong type, or
            inconsistent (for example an "answer" case with no gold sources).
    """
    if not isinstance(raw, dict):
        raise EvalCaseError(f"{where}: each line must be a JSON object")
    fields: Mapping[str, object] = raw

    missing = sorted(_FIELDS - fields.keys())
    if missing:
        raise EvalCaseError(f"{where}: missing fields: {', '.join(missing)}")
    unknown = sorted(fields.keys() - _FIELDS)
    if unknown:
        raise EvalCaseError(f"{where}: unknown fields: {', '.join(unknown)}")

    bucket_text = _get_str(fields, "bucket", where)
    behavior_text = _get_str(fields, "expected_behavior", where)
    try:
        bucket = Bucket(bucket_text)
        behavior = ExpectedBehavior(behavior_text)
    except ValueError as error:
        raise EvalCaseError(f"{where}: {error}") from error

    case = EvalCase(
        id=_get_str(fields, "id", where),
        bucket=bucket,
        category=_get_str(fields, "category", where),
        difficulty=_get_str(fields, "difficulty", where),
        expected_behavior=behavior,
        holdout=_get_bool(fields, "holdout", where),
        question=_get_str(fields, "question", where),
        reference_answer=_get_str(fields, "reference_answer", where),
        gold_sources=_get_str_tuple(fields, "gold_sources", where),
        provenance=_get_str(fields, "provenance", where),
        source_url=_get_str(fields, "source_url", where),
        needs_review=_get_bool(fields, "needs_review", where),
    )

    if not case.id.strip():
        raise EvalCaseError(f"{where}: field 'id' must not be empty")
    if not case.question.strip():
        raise EvalCaseError(f"{where}: case {case.id} has an empty question")
    if behavior is ExpectedBehavior.ANSWER and not case.has_gold_sources:
        raise EvalCaseError(
            f"{where}: case {case.id} expects an answer but has no gold_sources"
        )
    return case


def _selected(case: EvalCase, split: Split, include_needs_review: bool) -> bool:
    if case.needs_review and not include_needs_review:
        return False
    if split is Split.ALL:
        return True
    return case.holdout is (split is Split.HOLDOUT)


def load_cases(
    path: Path, *, split: Split, include_needs_review: bool
) -> list[EvalCase]:
    """Load, validate and filter evaluation cases.

    The whole file is validated before filtering, so an error is reported
    whatever the chosen split. There are deliberately no default values for
    the filters: the caller must state which part of the eval set is used.

    Args:
        path: Path to the JSONL file.
        split: Which cases to keep by their holdout flag.
        include_needs_review: Keep cases whose labels are not yet verified.

    Returns:
        The selected cases, in file order.

    Raises:
        EvalCaseError: If any line is invalid or an id appears twice.
        OSError: If the file cannot be read.
    """
    cases: list[EvalCase] = []
    first_line_of: dict[str, int] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            where = f"line {line_number}"
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as error:
                raise EvalCaseError(f"{where}: invalid JSON ({error.msg})") from error
            case = parse_case(raw, where)
            if case.id in first_line_of:
                raise EvalCaseError(
                    f"{where}: duplicate id {case.id} "
                    f"(first seen on line {first_line_of[case.id]})"
                )
            first_line_of[case.id] = line_number
            cases.append(case)
    return [c for c in cases if _selected(c, split, include_needs_review)]
