"""Tests for app.cloudflare_embedder."""

import json
import math

import httpx2
import pytest

from app.cloudflare_embedder import (
    EXPECTED_DIMENSION,
    CloudflareConfig,
    CloudflareEmbedder,
    EmbeddingError,
    PromptMode,
    load_cloudflare_embedder,
)

ACCOUNT_ID = "acct123"
TOKEN = "secret-token-value"
TASK = "Given a question, retrieve passages"


def make_vector(first: float = 3.0, second: float = 4.0) -> list[float]:
    """Return a vector of the expected size with two non-zero entries."""
    vector = [0.0] * EXPECTED_DIMENSION
    vector[0] = first
    vector[1] = second
    return vector


class Recorder:
    """Mock transport handler that records requests and returns a canned response."""

    def __init__(self, response: httpx2.Response) -> None:
        self.response = response
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self.response


def make_embedder(
    handler: Recorder | None = None,
    mode: PromptMode = "instruction",
    response: httpx2.Response | None = None,
) -> tuple[CloudflareEmbedder, Recorder]:
    """Build an embedder whose HTTP client uses a mock transport."""
    if handler is None:
        handler = Recorder(
            response or httpx2.Response(200, json={"result": {"data": [make_vector()]}})
        )
    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    config = CloudflareConfig(ACCOUNT_ID, TOKEN, TASK, mode)
    return CloudflareEmbedder(config, client), handler


def parse_literal(literal: str) -> list[float]:
    """Parse a pgvector literal into floats."""
    return [float(part) for part in literal[1:-1].split(",")]


def test_instruction_mode_sends_queries_and_instruction() -> None:
    # Arrange
    embedder, handler = make_embedder(mode="instruction")

    # Act
    embedder.embed("how to vacuum")

    # Assert
    request = handler.requests[0]
    assert request.url.path == (
        f"/client/v4/accounts/{ACCOUNT_ID}/ai/run/@cf/qwen/qwen3-embedding-0.6b"
    )
    assert request.headers["authorization"] == f"Bearer {TOKEN}"
    assert json.loads(request.content) == {
        "queries": "how to vacuum",
        "instruction": TASK,
    }


def test_text_mode_sends_preformatted_prompt() -> None:
    # Arrange
    embedder, handler = make_embedder(mode="text")

    # Act
    embedder.embed("how to vacuum")

    # Assert
    body = json.loads(handler.requests[0].content)
    assert body == {"text": f"Instruct: {TASK}\nQuery:how to vacuum"}


def test_vector_is_normalized_and_formatted_as_literal() -> None:
    # Arrange
    embedder, _ = make_embedder()

    # Act
    literal = embedder.embed("q")

    # Assert
    vector = parse_literal(literal)
    assert literal.startswith("[") and literal.endswith("]")
    assert len(vector) == EXPECTED_DIMENSION
    assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0, rel_tol=1e-9)
    assert math.isclose(vector[0], 0.6) and math.isclose(vector[1], 0.8)


def test_bare_data_shape_is_accepted() -> None:
    # Arrange
    response = httpx2.Response(200, json={"data": [make_vector()], "shape": [1, 1024]})
    embedder, _ = make_embedder(response=response)

    # Act
    literal = embedder.embed("q")

    # Assert
    assert len(parse_literal(literal)) == EXPECTED_DIMENSION


def test_http_error_reports_cloudflare_message_without_token() -> None:
    # Arrange
    body = {
        "success": False,
        "errors": [{"code": 10000, "message": "Authentication error"}],
    }
    embedder, _ = make_embedder(response=httpx2.Response(403, json=body))

    # Act
    with pytest.raises(EmbeddingError) as excinfo:
        embedder.embed("q")

    # Assert
    assert "403" in str(excinfo.value)
    assert "Authentication error" in str(excinfo.value)
    assert TOKEN not in str(excinfo.value)


def test_unreadable_error_body_is_handled() -> None:
    # Arrange
    embedder, _ = make_embedder(
        response=httpx2.Response(502, text="<html>bad gateway</html>")
    )

    # Act / Assert
    with pytest.raises(EmbeddingError, match="502"):
        embedder.embed("q")


def test_transport_failure_becomes_embedding_error() -> None:
    # Arrange
    def fail(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("boom", request=request)

    client = httpx2.Client(transport=httpx2.MockTransport(fail))
    embedder = CloudflareEmbedder(CloudflareConfig(ACCOUNT_ID, TOKEN), client)

    # Act / Assert
    with pytest.raises(EmbeddingError, match="ConnectError"):
        embedder.embed("q")


@pytest.mark.parametrize(
    "response",
    [
        httpx2.Response(200, text="not json"),
        httpx2.Response(200, json={"result": {}}),
        httpx2.Response(200, json=[1, 2, 3]),
        httpx2.Response(200, json={"result": {"data": []}}),
        httpx2.Response(200, json={"result": {"data": [[0.1] * 10]}}),
        httpx2.Response(200, json={"result": {"data": [make_vector(), make_vector()]}}),
        httpx2.Response(200, json={"result": {"data": [["x"] * EXPECTED_DIMENSION]}}),
        httpx2.Response(200, json={"result": {"data": [[0.0] * EXPECTED_DIMENSION]}}),
    ],
)
def test_malformed_responses_raise(response: httpx2.Response) -> None:
    # Arrange
    embedder, _ = make_embedder(response=response)

    # Act / Assert
    with pytest.raises(EmbeddingError):
        embedder.embed("q")


def test_config_repr_hides_token() -> None:
    # Arrange / Act
    text = repr(CloudflareConfig(ACCOUNT_ID, TOKEN))

    # Assert
    assert TOKEN not in text


def test_loader_reads_environment() -> None:
    # Arrange
    env = {"CLOUDFLARE_ACCOUNT_ID": ACCOUNT_ID, "CLOUDFLARE_API_TOKEN": TOKEN}

    # Act
    embedder = load_cloudflare_embedder(environ=env)

    # Assert
    assert isinstance(embedder, CloudflareEmbedder)
    embedder.close()


@pytest.mark.parametrize(
    ("env", "missing"),
    [
        ({}, "CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_API_TOKEN"),
        ({"CLOUDFLARE_ACCOUNT_ID": ACCOUNT_ID}, "CLOUDFLARE_API_TOKEN"),
        ({"CLOUDFLARE_API_TOKEN": " "}, "CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_API_TOKEN"),
    ],
)
def test_loader_names_missing_variables(env: dict[str, str], missing: str) -> None:
    with pytest.raises(ValueError, match=missing):
        load_cloudflare_embedder(environ=env)
