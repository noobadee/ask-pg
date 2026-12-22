"""Tests for app.protection."""

from datetime import UTC, datetime, timedelta

import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from app.protection import (
    DEFAULT_CORS_ORIGINS,
    DEFAULT_DAILY_LIMIT,
    DailyCapMiddleware,
    ProtectionSettings,
    install_protection,
    load_protection_settings,
)
from tests.auth_helpers import AUTH_HEADERS, AUTH_SETTINGS

ORIGIN = "https://docs.example.com"


class FakeClock:
    """A clock the test can move."""

    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


def build_app(settings: ProtectionSettings) -> FastAPI:
    """Build a small app with the same paths as the real API."""
    app = FastAPI()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ask")
    def ask() -> dict[str, str]:
        return {"answer": "x"}

    @app.post("/ask/stream")
    def ask_stream() -> StreamingResponse:
        return StreamingResponse(
            iter(["event: delta\n\n"]), media_type="text/event-stream"
        )

    @app.post("/retrieve")
    def retrieve() -> dict[str, str]:
        return {"passages": "x"}

    install_protection(app, settings, AUTH_SETTINGS)
    return app


def test_settings_defaults() -> None:
    # Arrange / Act
    settings = load_protection_settings({})

    # Assert
    assert settings.cors_origins == DEFAULT_CORS_ORIGINS
    assert settings.daily_limit == DEFAULT_DAILY_LIMIT


def test_settings_parse_origins_and_limit() -> None:
    # Arrange
    env = {
        "CORS_ALLOW_ORIGINS": f" {ORIGIN} , http://localhost:5173,,",
        "DAILY_ASK_LIMIT": "50",
    }

    # Act
    settings = load_protection_settings(env)

    # Assert
    assert settings.cors_origins == (ORIGIN, "http://localhost:5173")
    assert settings.daily_limit == 50


@pytest.mark.parametrize(
    "env",
    [
        {"CORS_ALLOW_ORIGINS": "*"},
        {"CORS_ALLOW_ORIGINS": f"{ORIGIN},*"},
        {"DAILY_ASK_LIMIT": "many"},
        {"DAILY_ASK_LIMIT": "0"},
        {"DAILY_ASK_LIMIT": "-3"},
    ],
)
def test_settings_reject_bad_values(env: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        load_protection_settings(env)


def test_cors_allows_listed_origin_and_blocks_other() -> None:
    # Arrange
    client = TestClient(
        build_app(ProtectionSettings((ORIGIN,), 10)), headers=AUTH_HEADERS
    )

    # Act
    allowed = client.get("/health", headers={"Origin": ORIGIN})
    other = client.get("/health", headers={"Origin": "https://evil.example"})

    # Assert
    assert allowed.headers["access-control-allow-origin"] == ORIGIN
    assert "access-control-allow-origin" not in other.headers


def test_cors_preflight_for_post() -> None:
    # Arrange
    client = TestClient(
        build_app(ProtectionSettings((ORIGIN,), 10)), headers=AUTH_HEADERS
    )

    # Act
    response = client.options(
        "/ask/stream",
        headers={
            "Origin": ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    # Assert
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == ORIGIN


def test_cap_rejects_after_limit_and_counts_both_paid_paths() -> None:
    # Arrange
    client = TestClient(
        build_app(ProtectionSettings((ORIGIN,), 2)), headers=AUTH_HEADERS
    )

    # Act
    first = client.post("/ask")
    second = client.post("/ask/stream")
    third = client.post("/ask")

    # Assert
    assert first.status_code == 200
    assert second.status_code == 200
    assert third.status_code == 429
    assert int(third.headers["retry-after"]) >= 1


def test_cap_does_not_touch_free_endpoints() -> None:
    # Arrange
    client = TestClient(
        build_app(ProtectionSettings((ORIGIN,), 1)), headers=AUTH_HEADERS
    )
    client.post("/ask")

    # Act
    health = client.get("/health")
    retrieve = client.post("/retrieve")

    # Assert
    assert health.status_code == 200
    assert retrieve.status_code == 200


def test_rejection_carries_cors_headers() -> None:
    # Arrange
    client = TestClient(
        build_app(ProtectionSettings((ORIGIN,), 1)), headers=AUTH_HEADERS
    )
    client.post("/ask", headers={"Origin": ORIGIN})

    # Act
    response = client.post("/ask", headers={"Origin": ORIGIN})

    # Assert
    assert response.status_code == 429
    assert response.headers["access-control-allow-origin"] == ORIGIN


def test_cap_resets_at_utc_midnight() -> None:
    # Arrange
    clock = FakeClock(datetime(2026, 12, 20, 23, 59, 0, tzinfo=UTC))
    app = FastAPI()

    @app.post("/ask")
    def ask() -> dict[str, str]:
        return {"answer": "x"}

    app.add_middleware(DailyCapMiddleware, limit=1, clock=clock)
    client = TestClient(app)
    assert client.post("/ask").status_code == 200
    rejected = client.post("/ask")

    # Act
    clock.now += timedelta(minutes=2)
    after_midnight = client.post("/ask")

    # Assert
    assert rejected.status_code == 429
    assert int(rejected.headers["retry-after"]) == 60
    assert after_midnight.status_code == 200


def test_stream_body_passes_through() -> None:
    # Arrange
    client = TestClient(
        build_app(ProtectionSettings((ORIGIN,), 5)), headers=AUTH_HEADERS
    )

    # Act
    response = client.post("/ask/stream")

    # Assert
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "event: delta" in response.text


def test_preflight_allows_authorization_header() -> None:
    """A signed-in browser request must pass its CORS preflight."""
    client = TestClient(
        build_app(ProtectionSettings((ORIGIN,), 10)), headers=AUTH_HEADERS
    )

    response = client.options(
        "/ask",
        headers={
            "Origin": ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )

    assert response.status_code == 200
    allowed = response.headers["access-control-allow-headers"].lower()
    assert "authorization" in allowed


def test_unauthenticated_requests_do_not_use_the_cap() -> None:
    """A 401 happens before the daily cap counts the request."""
    app = build_app(ProtectionSettings((ORIGIN,), 1))

    anonymous = TestClient(app).post("/ask")
    signed_in = TestClient(app, headers=AUTH_HEADERS).post("/ask")

    assert anonymous.status_code == 401
    assert signed_in.status_code == 200


def test_unauthorized_response_carries_cors_headers() -> None:
    """The browser must be able to read a 401."""
    client = TestClient(build_app(ProtectionSettings((ORIGIN,), 1)))

    response = client.post("/ask", headers={"Origin": ORIGIN})

    assert response.status_code == 401
    assert response.headers["access-control-allow-origin"] == ORIGIN
