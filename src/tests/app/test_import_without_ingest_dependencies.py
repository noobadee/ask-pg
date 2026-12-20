"""Guard: importing the API must not need the ingestion-only dependencies."""

import os
import subprocess
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[2]

BLOCKED_MODULES = ("torch", "transformers", "tokenizers", "lxml")

# Setting a module to None in sys.modules makes any import of it raise ImportError.
BLOCKING_SCRIPT = (
    "import sys\n"
    f"for name in {BLOCKED_MODULES!r}:\n"
    "    sys.modules[name] = None\n"
    "import app.main\n"
)


def test_importing_api_does_not_need_ingest_only_dependencies() -> None:
    """Importing ``app.main`` must succeed with the ingestion packages blocked."""
    # Arrange
    environment = {**os.environ, "PYTHONPATH": str(SRC_DIR)}

    # Act
    result = subprocess.run(
        [sys.executable, "-c", BLOCKING_SCRIPT],
        capture_output=True,
        text=True,
        env=environment,
        check=False,
    )

    # Assert
    assert result.returncode == 0, result.stderr
