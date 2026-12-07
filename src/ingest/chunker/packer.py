"""Size-based packing of blocks into chunks.

This is the default strategy and the fallback for every per-``doc_type``
strategy. It groups consecutive blocks, never cuts inside a block, and
prefers to start a new chunk at a heading once the current one is big
enough.
"""

import hashlib
from dataclasses import dataclass, replace

from ingest.chunker.models import Chunk, Unit, citation_url
from ingest.chunker.segmenter import Block, parse_blocks
from ingest.chunker.tokens import TokenCounter

KEEP_WITH_NEXT_KINDS: frozenset[str] = frozenset({"heading", "table_caption"})

_SizedBlock = tuple[Block, int]
