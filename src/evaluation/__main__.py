"""Print a summary of an evaluation file.

Usage:
    uv run python -m evaluation [path]
"""

import sys
from collections import Counter
from pathlib import Path

from evaluation.cases import EvalCaseError, Split, load_cases

DEFAULT_PATH = Path(__file__).parent / "data" / "pg_18_rag_eval_50.jsonl"


def main() -> int:
    """Validate the eval file and print counts per split and bucket.

    Returns:
        Process exit code: 0 on success, 1 if the file is invalid.
    """
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PATH
    try:
        every_case = load_cases(path, split=Split.ALL, include_needs_review=True)
        development = load_cases(
            path, split=Split.DEVELOPMENT, include_needs_review=False
        )
        holdout = load_cases(path, split=Split.HOLDOUT, include_needs_review=False)
    except (EvalCaseError, OSError) as error:
        print(f"Invalid eval file {path}: {error}")
        return 1

    print(f"{path}: {len(every_case)} cases")
    print(f"  development, reviewed only: {len(development)}")
    print(f"  holdout, reviewed only:     {len(holdout)}")
    print(f"  needs_review:               {sum(c.needs_review for c in every_case)}")
    print(
        f"  without gold sources:       {sum(not c.has_gold_sources for c in every_case)}"
    )
    for bucket, count in sorted(Counter(c.bucket for c in every_case).items()):
        print(f"  bucket {bucket}: {count}")
    for behavior, count in sorted(
        Counter(c.expected_behavior for c in every_case).items()
    ):
        print(f"  behavior {behavior}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
