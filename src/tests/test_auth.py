"""Tests for app.auth."""

import time

import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from app.auth import AuthSettings, ClerkAuthMiddleware, load_auth_settings
from tests.auth_helpers import AUTHORIZED_PARTY as ORIGIN
from tests.auth_helpers import ISSUER, PEM, make_token

OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture
def client() -> TestClient:
    """An app with one protected route that echoes the user id."""
    app = FastAPI()

    @app.post("/ask")
    def ask(request: Request) -> dict[str, str]:
        return {"user_id": request.state.user_id}

    app.add_middleware(
        ClerkAuthMiddleware, settings=AuthSettings(PEM, ISSUER, (ORIGIN,))
    )
    return TestClient(app)


def test_valid_token_exposes_user_id(client: TestClient) -> None:
    """A valid token reaches the route."""
    response = client.post("/ask", headers={"Authorization": f"Bearer {make_token()}"})

    assert response.status_code == 200
    assert response.json() == {"user_id": "user_1"}


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer not-a-token"},
        {"Authorization": f"Bearer {make_token(OTHER_KEY)}"},
        {"Authorization": f"Bearer {make_token(exp=int(time.time()) - 60)}"},
        {"Authorization": f"Bearer {make_token(iss='https://evil.example')}"},
        {"Authorization": f"Bearer {make_token(azp='https://evil.example')}"},
        {"Authorization": f"Bearer {make_token(azp=None)}"},
        {"Cookie": f"__session={make_token()}"},
    ],
    ids=[
        "missing",
        "garbage",
        "signature",
        "expired",
        "issuer",
        "azp",
        "no-azp",
        "cookie",
    ],
)
def test_bad_credentials_get_401(client: TestClient, headers: dict[str, str]) -> None:
    """Anything but a valid bearer session token is rejected."""
    response = client.post("/ask", headers=headers)

    assert response.status_code == 401
    assert "detail" in response.json()


def test_load_settings_restores_pem_line_breaks() -> None:
    """A one-line PEM is turned back into PEM."""
    env = {
        "CLERK_JWT_KEY": PEM.replace("\n", "\\n"),
        "CLERK_ISSUER": ISSUER,
        "CLERK_AUTHORIZED_PARTIES": ORIGIN,
    }

    assert load_auth_settings(env) == AuthSettings(PEM, ISSUER, (ORIGIN,))


def test_load_settings_requires_all_values() -> None:
    """Missing settings stop startup."""
    with pytest.raises(ValueError, match="must be set"):
        load_auth_settings({})
