"""Shared pytest setup."""

import pytest

from tests.auth_helpers import AUTHORIZED_PARTY, ISSUER, PEM


@pytest.fixture(autouse=True)
def clerk_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give create_app the Clerk settings it needs."""
    monkeypatch.setenv("CLERK_JWT_KEY", PEM)
    monkeypatch.setenv("CLERK_ISSUER", ISSUER)
    monkeypatch.setenv("CLERK_AUTHORIZED_PARTIES", AUTHORIZED_PARTY)
