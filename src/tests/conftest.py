"""Shared pytest setup."""

import pytest

from tests.auth_helpers import AUTHORIZED_PARTY, ISSUER, PEM
from unittest.mock import MagicMock


@pytest.fixture(autouse=True)
def clerk_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give create_app the Clerk settings it needs."""
    monkeypatch.setenv("CLERK_JWT_KEY", PEM)
    monkeypatch.setenv("CLERK_ISSUER", ISSUER)
    monkeypatch.setenv("CLERK_AUTHORIZED_PARTIES", AUTHORIZED_PARTY)


@pytest.fixture(autouse=True)
def session_database(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the sessions database, so every session starts empty."""
    monkeypatch.setenv("SESSIONS_POSTGRES_USER", "test")
    monkeypatch.setenv("SESSIONS_POSTGRES_PASSWORD", "test")
    monkeypatch.setattr("app.main.connection_settings", dict)
    monkeypatch.setattr("app.main._open_checked_pool", lambda _: MagicMock())
