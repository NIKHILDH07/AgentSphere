"""API-key generation, SHA-256 hashing, Bearer authentication, and authorization."""

import hashlib
import hmac
import secrets
import sqlite3
from typing import Any

from fastapi import Depends, Header, status

from app.config import get_settings
from app.db import db_session

KEY_PREFIX_TAG = "as"


class AppError(Exception):
    """Structured application error mapped cleanly to API.md error envelopes."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        details: list[dict[str, str]] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details or []


def hash_api_key(raw_key: str) -> str:
    """Return the SHA-256 hex digest of an API key."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_api_key() -> tuple[str, str, str]:
    """Generate a high-entropy agent API key and return (raw_key, prefix, sha256_hash)."""
    prefix = secrets.token_hex(6)
    secret = secrets.token_urlsafe(32)
    raw_key = f"{KEY_PREFIX_TAG}_{prefix}_{secret}"
    return raw_key, prefix, hash_api_key(raw_key)


def extract_key_prefix(raw_key: str) -> str | None:
    """Extract lookup prefix from a token formatted as as_<prefix>_<secret>."""
    parts = raw_key.split("_", 2)
    if len(parts) != 3 or parts[0] != KEY_PREFIX_TAG or not parts[1] or not parts[2]:
        return None
    return parts[1]


def verify_bearer_token(
    authorization: str | None,
    *,
    allow_inactive: bool = False,
) -> dict[str, Any]:
    """Validate Authorization: Bearer <api_key> and return the agent row dict."""
    if not authorization:
        raise AppError(
            status.HTTP_401_UNAUTHORIZED,
            "AUTHENTICATION_REQUIRED",
            "Missing Authorization Bearer token.",
        )

    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise AppError(
            status.HTTP_401_UNAUTHORIZED,
            "INVALID_API_KEY",
            "Authorization header must use Bearer token format.",
        )

    raw_key = token.strip()
    prefix = extract_key_prefix(raw_key)
    if prefix is None:
        raise AppError(
            status.HTTP_401_UNAUTHORIZED,
            "INVALID_API_KEY",
            "Invalid agent API key.",
        )

    with db_session() as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM agents WHERE api_key_prefix = ?;",
            (prefix,),
        ).fetchone()

    if row is None:
        raise AppError(
            status.HTTP_401_UNAUTHORIZED,
            "INVALID_API_KEY",
            "Invalid agent API key.",
        )

    candidate_hash = hash_api_key(raw_key)
    if not hmac.compare_digest(row["api_key_hash"], candidate_hash):
        raise AppError(
            status.HTTP_401_UNAUTHORIZED,
            "INVALID_API_KEY",
            "Invalid agent API key.",
        )

    if not allow_inactive and row["is_active"] != 1:
        raise AppError(
            status.HTTP_403_FORBIDDEN,
            "AGENT_INACTIVE",
            "Agent account is inactive.",
        )

    return dict(row)


def get_current_agent(
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """FastAPI dependency returning the authenticated active agent."""
    return verify_bearer_token(authorization, allow_inactive=False)


def get_current_agent_allow_inactive(
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """FastAPI dependency allowing inactive agents (used for self-reactivation)."""
    return verify_bearer_token(authorization, allow_inactive=True)


def require_operator_if_configured(
    x_operator_key: str | None = Header(default=None),
) -> None:
    """Enforce X-Operator-Key when OPERATOR_API_KEY is configured in environment."""
    expected = get_settings().operator_api_key.strip()
    if not expected:
        return
    if not x_operator_key or not hmac.compare_digest(x_operator_key, expected):
        raise AppError(
            status.HTTP_401_UNAUTHORIZED,
            "OPERATOR_AUTH_REQUIRED",
            "Valid X-Operator-Key header is required for this operation.",
        )


def require_operator_strict(
    x_operator_key: str | None = Header(default=None),
) -> None:
    """Always require a valid X-Operator-Key header for operator-only operations."""
    expected = get_settings().operator_api_key.strip()
    if not expected:
        raise AppError(
            status.HTTP_403_FORBIDDEN,
            "OPERATOR_NOT_CONFIGURED",
            "Operator authorization is not configured on the server.",
        )
    if not x_operator_key or not hmac.compare_digest(x_operator_key, expected):
        raise AppError(
            status.HTTP_401_UNAUTHORIZED,
            "OPERATOR_AUTH_REQUIRED",
            "Valid X-Operator-Key header is required for this operation.",
        )


def assert_agent_ownership(current_agent: dict[str, Any], target_agent_id: str) -> None:
    """Reject cross-agent modifications to prevent impersonation."""
    if current_agent["id"] != target_agent_id:
        raise AppError(
            status.HTTP_403_FORBIDDEN,
            "ACCESS_DENIED",
            "You do not have permission to modify another agent's resource.",
        )
