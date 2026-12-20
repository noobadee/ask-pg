"""Choose the query embedder: local model or Cloudflare Workers AI.

The concrete loaders are imported only when selected, so a deployment that
uses Cloudflare never imports the local model's heavy dependencies.
"""

import os
from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.embedder import QueryEmbedder

EMBEDDER_ENV_VAR = "EMBEDDER"
EMBEDDER_KINDS = ("local", "cloudflare")
DEFAULT_EMBEDDER_KIND = "local"


def load_query_embedder(kind: str) -> "QueryEmbedder":
    """Create the query embedder of the given kind.

    Args:
        kind: ``"local"`` or ``"cloudflare"``.

    Returns:
        The ready embedder.

    Raises:
        ValueError: If the kind is unknown, or the Cloudflare variables are
            missing.
        OSError: If the local model weights cannot be read.
    """
    if kind == "local":
        from app.embedder import load_local_embedder

        return load_local_embedder()
    if kind == "cloudflare":
        from app.cloudflare_embedder import load_cloudflare_embedder

        return load_cloudflare_embedder()
    raise ValueError(f"Unknown embedder {kind!r}; choose one of {EMBEDDER_KINDS}")


def load_query_embedder_from_env(
    environ: Mapping[str, str] | None = None,
) -> "QueryEmbedder":
    """Create the embedder named by the ``EMBEDDER`` environment variable.

    Args:
        environ: Mapping to read from. Defaults to ``os.environ``.

    Returns:
        The ready embedder; the local one when the variable is unset or blank.

    Raises:
        ValueError: If the variable holds an unknown kind.
    """
    env = os.environ if environ is None else environ
    kind = env.get(EMBEDDER_ENV_VAR, "").strip() or DEFAULT_EMBEDDER_KIND
    return load_query_embedder(kind)
