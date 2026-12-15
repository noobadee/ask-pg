"""Allow ``python -m embedder``."""

import sys

from ingest.embedder.cli import main

if __name__ == "__main__":
    sys.exit(main())
