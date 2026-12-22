"""Test keys, settings and tokens for Clerk authentication."""

import time

import jwt
from clerk_backend_api.security.types import TokenCategory
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from app.auth import AuthSettings

ISSUER = "https://example.clerk.accounts.dev"
AUTHORIZED_PARTY = "http://localhost:5173"
KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
PEM = (
    KEY.public_key()
    .public_bytes(
        serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    .decode()
    .strip()
)
AUTH_SETTINGS = AuthSettings(PEM, ISSUER, (AUTHORIZED_PARTY,))


def make_token(key: rsa.RSAPrivateKey = KEY, **overrides: str | int | None) -> str:
    """Sign a session token.

    Args:
        key: Signing key.
        **overrides: Claims to replace; None leaves a claim out.

    Returns:
        The encoded token.
    """
    now = int(time.time())
    claims: dict[str, str | int | None] = {
        "sub": "user_1",
        "iss": ISSUER,
        "azp": AUTHORIZED_PARTY,
        "iat": now,
        "exp": now + 3600,
    }
    claims |= overrides
    return jwt.encode(
        {name: value for name, value in claims.items() if value is not None},
        key,
        algorithm="RS256",
        headers={"cat": TokenCategory.SESSION_TOKEN.value},
    )


AUTH_HEADERS = {"Authorization": f"Bearer {make_token()}"}
