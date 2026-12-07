"""Token counting behind a small injectable interface.

The chunker only needs ``count(text) -> int``. Tests and quick iteration use
``WhitespaceTokenCounter``; production runs use ``QwenTokenCounter`` so chunk
sizes match what Qwen3-Embedding-0.6B will actually see.
"""

from typing import Protocol

DEFAULT_QWEN_MODEL = "Qwen/Qwen3-Embedding-0.6B"


class TokenCounter(Protocol):
    """Anything that can count tokens in a string."""

    def count(self, text: str) -> int:
        """Return the number of tokens in ``text``."""
        ...


class WhitespaceTokenCounter:
    """Count whitespace-separated words. Fast and deterministic, for tests."""

    def count(self, text: str) -> int:
        """Return the number of whitespace-separated words in ``text``."""
        return len(text.split())
