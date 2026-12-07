"""Tests for chunker.tokens."""

import sys
import types

import pytest

from ingest.chunker.tokens import (
    DEFAULT_QWEN_MODEL,
    QwenTokenCounter,
    WhitespaceTokenCounter,
)


class _StubEncoding:
    """Minimal stand-in for a tokenizers Encoding."""

    def __init__(self, ids: list[int]) -> None:
        self._ids = ids

    @property
    def ids(self) -> list[int]:
        """Token ids."""
        return self._ids


class _StubTokenizer:
    """Tokenizer stub that records how it was called."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, bool]] = []

    def encode(
        self, sequence: str, *, add_special_tokens: bool = True
    ) -> _StubEncoding:
        """Encode one id per character, and record the call."""
        self.calls.append((sequence, add_special_tokens))
        return _StubEncoding(list(range(len(sequence))))


def test_whitespace_counter_counts_words() -> None:
    counter = WhitespaceTokenCounter()

    assert counter.count("a  b\nc\td") == 4
    assert counter.count("") == 0


def test_qwen_counter_counts_ids_without_special_tokens() -> None:
    tokenizer = _StubTokenizer()
    counter = QwenTokenCounter(tokenizer)

    assert counter.count("abcd") == 4
    assert tokenizer.calls == [("abcd", False)]


def test_qwen_counter_from_pretrained_loads_named_tokenizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[str] = []

    class FakeTokenizer:
        @staticmethod
        def from_pretrained(identifier: str) -> _StubTokenizer:
            loaded.append(identifier)
            return _StubTokenizer()

    class FakeTokenizersModule(types.ModuleType):
        Tokenizer = FakeTokenizer

    fake_module = FakeTokenizersModule("tokenizers")
    monkeypatch.setitem(sys.modules, "tokenizers", fake_module)

    counter = QwenTokenCounter.from_pretrained()

    assert loaded == [DEFAULT_QWEN_MODEL]
    assert counter.count("xy") == 2
