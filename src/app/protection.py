"""Browser-facing protection for the API: CORS and a daily cap on paid calls.

Per-client rate limiting is deliberately left to the reverse proxy (for
example nginx ``limit_req``), which sees the real client address. This module
adds the two things the proxy cannot do for us:

* a CORS allow-list read from the environment, and
* a global daily cap on the endpoints that call the paid LLM, as a backstop
  for the Anthropic spend limit.

The cap is an in-process counter, so it is exact for a single uvicorn worker.
With several workers each one counts separately and the effective cap is the
limit multiplied by the number of workers.
"""

import logging
import os
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app.auth import PAID_PATHS, AuthSettings, ClerkAuthMiddleware

logger = logging.getLogger(__name__)

DEFAULT_CORS_ORIGINS = ("http://localhost:5173",)
DEFAULT_DAILY_LIMIT = 2000
CORS_ENV_VAR = "CORS_ALLOW_ORIGINS"
DAILY_LIMIT_ENV_VAR = "DAILY_ASK_LIMIT"


@dataclass(frozen=True)
class ProtectionSettings:
    """Settings for CORS and the daily cap.

    Attributes:
        cors_origins: Exact origins allowed to call the API from a browser.
        daily_limit: Maximum number of paid requests per UTC day.
    """

    cors_origins: tuple[str, ...]
    daily_limit: int


def load_protection_settings(
    environ: Mapping[str, str] | None = None,
) -> ProtectionSettings:
    """Read protection settings from environment variables.

    ``CORS_ALLOW_ORIGINS`` is a comma-separated list of origins and defaults
    to the Vite dev server. ``DAILY_ASK_LIMIT`` is a positive integer.

    Args:
        environ: Mapping to read from. Defaults to ``os.environ``.

    Returns:
        The parsed settings.

    Raises:
        ValueError: If an origin is a wildcard, or the limit is not a
            positive integer.
    """
    env = os.environ if environ is None else environ

    raw_origins = env.get(CORS_ENV_VAR, "")
    origins = tuple(item.strip() for item in raw_origins.split(",") if item.strip())
    if not origins:
        origins = DEFAULT_CORS_ORIGINS
    if "*" in origins:
        raise ValueError(f"{CORS_ENV_VAR} must list explicit origins, not '*'")

    raw_limit = env.get(DAILY_LIMIT_ENV_VAR, "")
    if not raw_limit.strip():
        return ProtectionSettings(origins, DEFAULT_DAILY_LIMIT)
    try:
        limit = int(raw_limit)
    except ValueError:
        raise ValueError(
            f"{DAILY_LIMIT_ENV_VAR} must be an integer, got {raw_limit!r}"
        ) from None
    if limit < 1:
        raise ValueError(f"{DAILY_LIMIT_ENV_VAR} must be at least 1, got {limit}")
    return ProtectionSettings(origins, limit)


class DailyCapMiddleware:
    """ASGI middleware that caps paid POST requests per UTC day.

    Pure ASGI (not ``BaseHTTPMiddleware``) so server-sent event responses
    stream through untouched. Requests over the cap get HTTP 429 with a
    ``Retry-After`` header before any work is done.
    """

    def __init__(
        self,
        app: ASGIApp,
        limit: int,
        paths: Collection[str] = PAID_PATHS,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        """Create the middleware.

        Args:
            app: The wrapped ASGI application.
            limit: Maximum paid requests per UTC day.
            paths: Request paths that count against the cap.
            clock: Returns the current time; injectable for tests.
        """
        self._app = app
        self._limit = limit
        self._paths = frozenset(paths)
        self._clock = clock or (lambda: datetime.now(UTC))
        self._day = self._clock().date()
        self._count = 0

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Admit or reject one ASGI call.

        Args:
            scope: The ASGI connection scope.
            receive: The ASGI receive channel.
            send: The ASGI send channel.
        """
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"] not in self._paths
        ):
            await self._app(scope, receive, send)
            return

        now = self._clock()
        if now.date() != self._day:
            self._day = now.date()
            self._count = 0

        if self._count >= self._limit:
            response = JSONResponse(
                {
                    "detail": "The daily request limit has been reached. Try again tomorrow."
                },
                status_code=429,
                headers={"Retry-After": str(self._seconds_until_reset(now))},
            )
            await response(scope, receive, send)
            return

        self._count += 1
        if self._count == self._limit:
            logger.warning("Daily cap of %d paid requests reached", self._limit)
        await self._app(scope, receive, send)

    @staticmethod
    def _seconds_until_reset(now: datetime) -> int:
        """Return whole seconds from ``now`` until the next UTC midnight."""
        tomorrow = datetime.combine(now.date() + timedelta(days=1), datetime.min.time())
        return max(1, int((tomorrow - now.replace(tzinfo=None)).total_seconds()))


def install_protection(
    app: FastAPI, settings: ProtectionSettings, auth: AuthSettings
) -> None:
    """Add the daily cap, authentication and CORS middleware to an application.

    CORS is added last so it is the outermost layer, then authentication,
    so anonymous requests never count. A 401 or 429 still carries CORS headers and the browser can read it.

    Args:
        app: The FastAPI application.
        settings: Settings from :func:`load_protection_settings`.
        auth: Settings from :func:`app.auth.load_auth_settings`.
    """
    app.add_middleware(DailyCapMiddleware, limit=settings.daily_limit)
    app.add_middleware(ClerkAuthMiddleware, settings=auth)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
        allow_credentials=False,
    )
