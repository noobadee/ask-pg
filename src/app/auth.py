"""Clerk session token verification for the paid endpoints.

Tokens are verified locally with the instance's public key, so no Clerk secret
key is needed and no request is made to Clerk.
"""

import logging
import os
from collections.abc import Collection, Mapping
from dataclasses import dataclass

from clerk_backend_api.security import authenticate_request
from clerk_backend_api.security.types import AuthenticateRequestOptions
from cryptography.hazmat.primitives.serialization import load_pem_public_key
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

logger = logging.getLogger(__name__)

PAID_PATHS = frozenset({"/ask", "/ask/stream"})


@dataclass(frozen=True)
class AuthSettings:
    """Settings for verifying Clerk session tokens.

    Attributes:
        jwt_key: The instance's public key in PEM form.
        issuer: Expected ``iss`` claim (the Frontend API URL).
        authorized_parties: Frontend origins accepted in the ``azp`` claim.
    """

    jwt_key: str
    issuer: str
    authorized_parties: tuple[str, ...]


def load_auth_settings(environ: Mapping[str, str] | None = None) -> AuthSettings:
    """Read authentication settings from environment variables.

    Args:
        environ: Mapping to read from. Defaults to ``os.environ``.

    Returns:
        The parsed settings.

    Raises:
        ValueError: If a setting is missing or the public key is not valid PEM.
    """
    env = os.environ if environ is None else environ
    # A one-line env file stores the PEM line breaks as a literal backslash-n.
    jwt_key = env.get("CLERK_JWT_KEY", "").replace("\\n", "\n").strip()
    issuer = env.get("CLERK_ISSUER", "").strip()
    raw_parties = env.get("CLERK_AUTHORIZED_PARTIES", "")
    parties = tuple(item.strip() for item in raw_parties.split(",") if item.strip())

    if not (jwt_key and issuer and parties):
        raise ValueError(
            "CLERK_JWT_KEY, CLERK_ISSUER and CLERK_AUTHORIZED_PARTIES must be set"
        )
    load_pem_public_key(jwt_key.encode())
    return AuthSettings(jwt_key, issuer, parties)


class ClerkAuthMiddleware:
    """ASGI middleware that requires a Clerk session token on paid POSTs.

    On success the Clerk user id is stored in ``scope["state"]["user_id"]``.
    """

    def __init__(
        self,
        app: ASGIApp,
        settings: AuthSettings,
        paths: Collection[str] = PAID_PATHS,
    ) -> None:
        """Create the middleware.

        Args:
            app: The wrapped ASGI application.
            settings: Settings from :func:`load_auth_settings`.
            paths: Request paths that require a signed-in user.
        """
        self._app = app
        self._issuer = settings.issuer
        self._paths = frozenset(paths)
        self._options = AuthenticateRequestOptions(
            jwt_key=settings.jwt_key,
            authorized_parties=list(settings.authorized_parties),
            accepts_token=["session_token"],
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Admit or reject one ASGI call.

        Args:
            scope: The ASGI connection scope.
            receive: The ASGI receive channel.
            send: The ASGI send channel.
        """
        protected = scope["type"] == "http" and (
            (scope["method"] == "POST" and scope["path"] in self._paths)
            or (scope["path"] == "/session" and scope["method"] in {"GET", "DELETE"})
        )
        if not protected:
            await self._app(scope, receive, send)
            return

        user_id = self._verified_user_id(Request(scope))
        if user_id is None:
            response = JSONResponse(
                {"detail": "Sign in to ask a question."},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
            await response(scope, receive, send)
            return

        scope.setdefault("state", {})["user_id"] = user_id
        await self._app(scope, receive, send)

    def _verified_user_id(self, request: Request) -> str | None:
        """Return the user id from a valid bearer token, or None."""
        # The SDK also accepts a session cookie; this API only takes the header.
        if not request.headers.get("Authorization", "").startswith("Bearer "):
            return None

        state = authenticate_request(request, self._options)
        payload = state.payload
        if not state.is_signed_in or payload is None:
            logger.info("rejected session token: %s", state.reason)
            return None
        # The SDK does not check the issuer.
        if payload.get("iss") != self._issuer:
            logger.info("rejected session token: wrong issuer")
            return None
        return payload["sub"]
