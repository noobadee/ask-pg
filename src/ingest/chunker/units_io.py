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
