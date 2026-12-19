"""Unit tests for app.generator."""

from unittest.mock import MagicMock

import anthropic
import httpx2
import pytest
from anthropic.types import TextBlock

from app.generator import (
    HAIKU_MODEL,
    AnthropicConfig,
    AnthropicGenerator,
    GenerationError,
)


def make_error() -> anthropic.APIConnectionError:
    """Build a connection error without touching the network."""
    request = httpx2.Request("POST", "https://example.invalid")
    return anthropic.APIConnectionError(request=request)


def test_generate_joins_text_blocks() -> None:
    client = MagicMock()
    client.messages.create.return_value.content = [
        TextBlock(type="text", text="Hello, "),
        TextBlock(type="text", text="world."),
    ]
    generator = AnthropicGenerator(client, AnthropicConfig())

    result = generator.generate("system prompt", "user prompt")

    assert result == "Hello, world."


def test_generate_passes_model_and_prompts() -> None:
    client = MagicMock()
    client.messages.create.return_value.content = []
    generator = AnthropicGenerator(client, AnthropicConfig(max_tokens=256))

    generator.generate("sys", "usr")

    client.messages.create.assert_called_once_with(
        model=HAIKU_MODEL,
        max_tokens=256,
        system="sys",
        messages=[{"role": "user", "content": "usr"}],
    )


def test_generate_wraps_api_errors() -> None:
    client = MagicMock()
    client.messages.create.side_effect = make_error()
    generator = AnthropicGenerator(client, AnthropicConfig())

    with pytest.raises(GenerationError):
        generator.generate("sys", "usr")


def test_stream_yields_chunks() -> None:
    client = MagicMock()
    stream_context = client.messages.stream.return_value.__enter__.return_value
    stream_context.text_stream = iter(["a", "b", "c"])
    generator = AnthropicGenerator(client, AnthropicConfig())

    chunks = list(generator.stream("sys", "usr"))

    assert chunks == ["a", "b", "c"]


def test_stream_wraps_api_errors() -> None:
    client = MagicMock()
    client.messages.stream.side_effect = make_error()
    generator = AnthropicGenerator(client, AnthropicConfig())

    with pytest.raises(GenerationError):
        list(generator.stream("sys", "usr"))


def test_generate_raises_when_response_is_truncated() -> None:
    client = MagicMock()
    response = client.messages.create.return_value
    response.stop_reason = "max_tokens"
    response.usage.output_tokens = 4096
    response.content = [TextBlock(type="text", text="cut off mid-wor")]
    generator = AnthropicGenerator(client, AnthropicConfig())

    with pytest.raises(GenerationError, match="truncated"):
        generator.generate("sys", "usr")


def test_stream_raises_when_response_is_truncated() -> None:
    client = MagicMock()
    stream_context = client.messages.stream.return_value.__enter__.return_value
    stream_context.text_stream = iter(["partial"])
    stream_context.get_final_message.return_value.stop_reason = "max_tokens"
    generator = AnthropicGenerator(client, AnthropicConfig())

    with pytest.raises(GenerationError, match="truncated"):
        list(generator.stream("sys", "usr"))
