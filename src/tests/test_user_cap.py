"""Tests for the per-user daily cap."""

from datetime import UTC, datetime, timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.types import Receive, Scope, Send

from app.protection import (
    DEFAULT_USER_DAILY_LIMIT,
    DailyCapMiddleware,
    ProtectionSettings,
    install_protection,
    load_protection_settings,
)
from tests.auth_helpers import AUTH_SETTINGS, make_token


def build_app(daily_limit: int, user_limit: int) -> FastAPI:
    """Build a protected app with one paid route."""
    app = FastAPI()

    @app.post("/ask")
    def ask() -> dict[str, str]:
        return {"answer": "x"}

    settings = ProtectionSettings(("http://localhost:5173",), daily_limit, user_limit)
    install_protection(app, settings, AUTH_SETTINGS)
    return app


def sign_in(user_id: str) -> dict[str, str]:
    """Build the headers of a signed-in user."""
    return {"Authorization": f"Bearer {make_token(sub=user_id)}"}


def test_each_user_has_a_separate_cap() -> None:
    """One user reaching the cap does not block another."""
    client = TestClient(build_app(daily_limit=10, user_limit=2))

    first = [client.post("/ask", headers=sign_in("a")) for _ in range(3)]
    other = client.post("/ask", headers=sign_in("b"))

    assert [response.status_code for response in first] == [200, 200, 429]
    assert "your questions" in first[2].json()["detail"]
    assert int(first[2].headers["retry-after"]) >= 1
    assert other.status_code == 200


def test_rejected_requests_do_not_use_the_global_cap() -> None:
    """A user over their cap cannot drain everyone else's budget."""
    client = TestClient(build_app(daily_limit=2, user_limit=1))

    for _ in range(5):
        client.post("/ask", headers=sign_in("a"))
    other = client.post("/ask", headers=sign_in("b"))
    third = client.post("/ask", headers=sign_in("c"))

    assert other.status_code == 200
    assert third.status_code == 429


def test_user_cap_resets_at_utc_midnight() -> None:
    """Counts start again on the next UTC day."""
    now = [datetime(2026, 12, 22, 23, 59, tzinfo=UTC)]
    capped = DailyCapMiddleware(
        build_app(daily_limit=10, user_limit=10),
        limit=10,
        user_limit=1,
        clock=lambda: now[0],
    )

    async def as_user(scope: Scope, receive: Receive, send: Send) -> None:
        scope.setdefault("state", {})["user_id"] = "a"
        await capped(scope, receive, send)

    client = TestClient(as_user)
    headers = sign_in("a")
    assert client.post("/ask", headers=headers).status_code == 200
    assert client.post("/ask", headers=headers).status_code == 429

    now[0] += timedelta(minutes=2)

    assert client.post("/ask", headers=headers).status_code == 200


def test_user_limit_setting() -> None:
    """The limit defaults to 30, can be changed and must be positive."""
    assert load_protection_settings({}).user_daily_limit == DEFAULT_USER_DAILY_LIMIT
    changed = load_protection_settings({"DAILY_USER_ASK_LIMIT": "5"})
    assert changed.user_daily_limit == 5
    with pytest.raises(ValueError):
        load_protection_settings({"DAILY_USER_ASK_LIMIT": "0"})
