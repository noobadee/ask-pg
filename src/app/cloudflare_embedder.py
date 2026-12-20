"""Query embedding through Cloudflare Workers AI.

``CloudflareEmbedder`` satisfies the ``QueryEmbedder`` protocol from
``app.embedder`` (it has the same ``embed`` method) without importing that
module, so a deployment that only uses Cloudflare never loads the local model.

The model is the same Qwen3-Embedding-0.6B used to embed the documents, so the
vectors live in the same space. Two ways of sending the instruction are
supported because the hosted API does not say how it formats it:

* ``instruction``: send ``queries`` plus ``instruction`` and let Cloudflare
  build the prompt.
* ``text``: build ``Instruct: {task}\\nQuery:{query}`` here, exactly as the
  local encoder does, and send it as plain ``text``.

``evaluation/embedder_parity.py`` compares both against the local vectors and
shows which one to use.
"""

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

import httpx2

from ingest.embedder.queries import DEFAULT_TASK

CLOUDFLARE_MODEL = "@cf/qwen/qwen3-embedding-0.6b"
CLOUDFLARE_BASE_URL = "https://api.cloudflare.com/client/v4"
EXPECTED_DIMENSION = 1024
ACCOUNT_ID_ENV_VAR = "CLOUDFLARE_ACCOUNT_ID"
API_TOKEN_ENV_VAR = "CLOUDFLARE_API_TOKEN"

PromptMode = Literal["instruction", "text"]


class EmbeddingError(RuntimeError):
    """Raised when a query cannot be embedded."""


@dataclass(frozen=True)
class CloudflareConfig:
    """Settings for the Cloudflare embedder.

    Attributes:
        account_id: Cloudflare account identifier.
        api_token: API token with Workers AI permission. Hidden from ``repr``.
        task: Task description placed in the instruction.
        mode: How the instruction is sent, see the module docstring.
        timeout_seconds: Total timeout for one request.
    """

    account_id: str
    api_token: str = field(repr=False)
    task: str = DEFAULT_TASK
    mode: PromptMode = "instruction"
    timeout_seconds: float = 10.0


class CloudflareEmbedder:
    """Embed queries with the hosted Qwen3 embedding model."""

    def __init__(
        self,
        config: CloudflareConfig,
        client: httpx2.Client | None = None,
    ) -> None:
        """Store the settings and prepare the HTTP client.

        Args:
            config: Account, token, task and prompt mode.
            client: HTTP client to use; created when omitted. Tests pass one
                with a mock transport.
        """
        self._config = config
        self._client = client or httpx2.Client(
            timeout=httpx2.Timeout(config.timeout_seconds)
        )
        self._url = f"{CLOUDFLARE_BASE_URL}/accounts/{config.account_id}/ai/run/{CLOUDFLARE_MODEL}"

    def embed(self, query: str) -> str:
        """Embed one question.

        Args:
            query: Question string.

        Returns:
            The unit-length vector as a pgvector text literal.

        Raises:
            EmbeddingError: If the request fails, Cloudflare returns an error,
                or the response is not one vector of the expected size.
        """
        try:
            response = self._client.post(
                self._url,
                headers={"Authorization": f"Bearer {self._config.api_token}"},
                json=self._payload(query),
            )
        except httpx2.HTTPError as error:
            raise EmbeddingError(
                f"Cloudflare request failed: {type(error).__name__}"
            ) from error

        if response.is_error:
            raise EmbeddingError(
                f"Cloudflare returned HTTP {response.status_code}: "
                f"{_error_summary(response)}"
            )

        vector = _normalize(_extract_vector(response))
        return f"[{','.join(map(repr, vector))}]"

    def close(self) -> None:
        """Close the HTTP client."""
        self._client.close()

    def _payload(self, query: str) -> dict[str, str]:
        """Build the request body for the configured prompt mode."""
        task = self._config.task
        if self._config.mode == "instruction":
            return {"queries": query, "instruction": task}
        return {"text": f"Instruct: {task}\nQuery:{query}"}


def load_cloudflare_embedder(
    mode: PromptMode = "instruction",
    task: str = DEFAULT_TASK,
    environ: Mapping[str, str] | None = None,
) -> CloudflareEmbedder:
    """Create the embedder from environment variables.

    Args:
        mode: How the instruction is sent.
        task: Task description for the instruction.
        environ: Mapping to read from. Defaults to ``os.environ``.

    Returns:
        The embedder, ready to use.

    Raises:
        ValueError: If the account id or the API token is not set.
    """
    env = os.environ if environ is None else environ
    account_id = env.get(ACCOUNT_ID_ENV_VAR, "").strip()
    api_token = env.get(API_TOKEN_ENV_VAR, "").strip()
    missing = [
        name
        for name, value in (
            (ACCOUNT_ID_ENV_VAR, account_id),
            (API_TOKEN_ENV_VAR, api_token),
        )
        if not value
    ]
    if missing:
        raise ValueError(f"Missing environment variables: {', '.join(missing)}")
    return CloudflareEmbedder(CloudflareConfig(account_id, api_token, task, mode))


def _error_summary(response: httpx2.Response) -> str:
    """Return Cloudflare's error messages, or a placeholder if unreadable."""
    try:
        body = response.json()
    except ValueError:
        return "unreadable body"
    errors = body.get("errors") if isinstance(body, dict) else None
    if not isinstance(errors, list):
        return "no error details"
    messages = [
        str(item["message"])
        for item in errors
        if isinstance(item, dict) and "message" in item
    ]
    return "; ".join(messages) or "no error details"


def _extract_vector(response: httpx2.Response) -> list[float]:
    """Pull the single embedding out of a response body.

    Accepts both the REST shape ``{"result": {"data": ...}}`` and the bare
    ``{"data": ...}`` shape.

    Raises:
        EmbeddingError: If the body is not exactly one vector of the expected
            size with finite numbers.
    """
    try:
        body = response.json()
    except ValueError as error:
        raise EmbeddingError("Cloudflare response is not valid JSON") from error

    result = body.get("result", body) if isinstance(body, dict) else None
    data = result.get("data") if isinstance(result, dict) else None
    if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], list):
        raise EmbeddingError("Cloudflare response does not hold exactly one vector")

    vector = data[0]
    if len(vector) != EXPECTED_DIMENSION:
        raise EmbeddingError(
            f"Expected {EXPECTED_DIMENSION} dimensions, got {len(vector)}"
        )
    if not all(
        isinstance(value, int | float) and math.isfinite(value) for value in vector
    ):
        raise EmbeddingError("Cloudflare vector holds non-numeric or non-finite values")
    return [float(value) for value in vector]


def _normalize(vector: list[float]) -> list[float]:
    """Scale a vector to unit length.

    Raises:
        EmbeddingError: If the vector is all zeros.
    """
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        raise EmbeddingError("Cloudflare returned a zero vector")
    return [value / norm for value in vector]
