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


class _Encoding(Protocol):
    """The part of a tokenizers Encoding that we use."""

    @property
    def ids(self) -> list[int]:
        """Token ids of the encoded text."""
        ...


class _Encoder(Protocol):
    """The part of a tokenizers Tokenizer that we use."""

    def encode(self, sequence: str, *, add_special_tokens: bool = True) -> _Encoding:
        """Encode text into tokens."""
        ...


class QwenTokenCounter:
    """Count tokens with the Qwen3-Embedding tokenizer.

    Special tokens are excluded; the model adds one end-of-text token at
    embedding time, which is negligible for chunk sizing.
    """

    def __init__(self, tokenizer: _Encoder) -> None:
        """Wrap an already-loaded tokenizer.

        Args:
            tokenizer: Object with a ``tokenizers.Tokenizer``-style ``encode``.
        """
        self._tokenizer = tokenizer

    @classmethod
    def from_pretrained(
        cls, identifier: str = DEFAULT_QWEN_MODEL
    ) -> "QwenTokenCounter":
        """Load the tokenizer by hub name or local ``tokenizer.json`` path.

        Args:
            identifier: Hugging Face model id.

        Returns:
            A counter backed by that tokenizer.

        Raises:
            ImportError: If the ``tokenizers`` package is not installed.
        """
        from tokenizers import Tokenizer

        return cls(Tokenizer.from_pretrained(identifier))

    def count(self, text: str) -> int:
        """Return the number of Qwen tokens in ``text``."""
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)
