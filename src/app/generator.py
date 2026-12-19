"""Text generation behind a small, swappable interface."""

import logging
import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

import anthropic
from anthropic.types import TextBlock

logger = logging.getLogger(__name__)

HAIKU_MODEL = "claude-haiku-5-5"
SONNET_MODEL = "claude-sonnet-5-5"


class GenerationError(RuntimeError):
    """Raised when the model provider cannot produce a response."""


class TextGenerator(Protocol):
    """A provider-agnostic text generation client."""

    def generate(self, system: str, user: str) -> str:
        """Return the complete response text.

        Args:
            system: System prompt.
            user: User message.

        Returns:
            The generated text.

        Raises:
            GenerationError: If the provider request fails.
        """
        ...

    def stream(self, system: str, user: str) -> Iterator[str]:
        """Yield the response text in chunks as it is generated.

        Args:
            system: System prompt.
            user: User message.

        Yields:
            Successive text chunks.

        Raises:
            GenerationError: If the provider request fails.
        """
        ...


@dataclass(frozen=True)
class AnthropicConfig:
    """Settings for the Anthropic generator.

    Attributes:
        model: Model identifier.
        max_tokens: Upper bound on generated tokens, including any hidden
            reasoning tokens.
    """

    model: str = HAIKU_MODEL
    max_tokens: int = 4096


class AnthropicGenerator:
    """Generates text with the Anthropic Messages API."""

    def __init__(self, client: anthropic.Anthropic, config: AnthropicConfig) -> None:
        """Store the client and configuration.

        Args:
            client: A configured Anthropic client.
            config: Model settings.
        """

        self._client = client
        self._config = config

    def generate(self, system: str, user: str) -> str:
        """Return the complete response text.

        Args:
            system: System prompt.
            user: User message.

        Returns:
            The generated text.

        Raises:
            GenerationError: If the Anthropic request fails or the response
                was truncated at max_tokens.
        """

        try:
            response = self._client.messages.create(
                model=self._config.model,
                max_tokens=self._config.max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
        except anthropic.APIError as error:
            raise self._wrap(error) from error

        self._raise_if_truncated(response.stop_reason, response.usage.output_tokens)

        return "".join(
            block.text for block in response.content if isinstance(block, TextBlock)
        )

    def stream(self, system: str, user: str) -> Iterator[str]:
        """Yield the response text in chunks as it is generated.

        Args:
            system: System prompt.
            user: User message.

        Yields:
            Successive text chunks.

        Raises:
            GenerationError: If the Anthropic request fails or the response
                was truncated at max_tokens.
        """

        try:
            with self._client.messages.stream(
                model=self._config.model,
                max_tokens=self._config.max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
            ) as stream:
                yield from stream.text_stream
                final_message = stream.get_final_message()
        except anthropic.APIError as error:
            raise self._wrap(error) from error

        self._raise_if_truncated(
            final_message.stop_reason, final_message.usage.output_tokens
        )

    @staticmethod
    def _wrap(error: anthropic.APIError) -> GenerationError:
        """Log a provider error and convert it to a GenerationError."""

        logger.error("Anthropic request failed: %s", type(error).__name__)

        return GenerationError(f"Anthropic request failed: {type(error).__name__}")

    @staticmethod
    def _raise_if_truncated(stop_reason: str | None, output_tokens: int) -> None:
        """Raise if the response stopped because it hit max_tokens."""

        if stop_reason == "max_tokens":
            logger.warning(
                "Anthropic response truncated at %d output tokens", output_tokens
            )

            raise GenerationError("The model response was truncated at max_tokens")


def load_anthropic_generator() -> AnthropicGenerator:
    """Create the Anthropic generator from the environment.

    The SDK reads ANTHROPIC_API_KEY itself. The model comes from the optional
    GENERATION_MODEL variable and defaults to Haiku.

    Returns:
        The ready generator.
    """

    model = os.environ.get("GENERATION_MODEL", HAIKU_MODEL)
    client = anthropic.Anthropic(timeout=60.0)

    return AnthropicGenerator(client, AnthropicConfig(model=model))
