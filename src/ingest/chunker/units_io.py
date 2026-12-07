"""Reading ``units.jsonl`` and selecting subsets for fast iteration."""

import json
import logging
from collections.abc import Iterable, Iterator
from pathlib import Path

from ingest.chunker.models import Unit, unit_from_record

logger = logging.getLogger(__name__)


def iter_units(lines: Iterable[str]) -> Iterator[Unit]:
    """Parse JSON Lines text into Units, skipping blank lines.

    Args:
        lines: Lines of a ``units.jsonl`` file.

    Yields:
        One Unit per non-blank line.

    Raises:
        ValueError: If a line is not valid JSON, is not an object, or lacks
            a required field. The message includes the line number.
    """

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue

        try:
            record = json.loads(line)

            if not isinstance(record, dict):
                raise ValueError("line is not a JSON object")

            yield unit_from_record(record)

        except (json.JSONDecodeError, ValueError) as error:
            logger.error("Bad unit record at line %d: %s", line_number, error)
            raise ValueError(f"units line {line_number}: {error}") from error


def load_units(path: Path) -> list[Unit]:
    """Load all units from a ``units.jsonl`` file.

    Args:
        path: Path to the file.

    Returns:
        All units, in file order.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If a record is invalid (see ``iter_units``).
    """

    with path.open(encoding="utf-8") as handle:
        return list(iter_units(handle))


def select_units(
    units: Iterable[Unit],
    doc_types: frozenset[str] | None = None,
    unit_ids: frozenset[str] | None = None,
) -> Iterator[Unit]:
    """Filter units for development runs.

    A unit is kept if it matches every filter that is given.

    Args:
        units: Units to filter.
        doc_types: Keep only these ``doc_type`` values, if given.
        unit_ids: Keep only these unit ids, if given.

    Yields:
        Matching units, in input order.
    """

    for unit in units:
        if doc_types is not None and unit.doc_type not in doc_types:
            continue
        if unit_ids is not None and unit.id not in unit_ids:
            continue

        yield unit
