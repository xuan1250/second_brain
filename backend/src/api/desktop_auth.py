"""Loopback desktop authentication helpers shared between the sidecar supervisor and FastAPI."""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import time
from typing import Final

DESKTOP_SESSION_COOKIE: Final[str] = "sb_desktop_session"
DESKTOP_TOKEN_HEADER: Final[str] = "X-Desktop-Token"
DEFAULT_AUTH_CODE_TTL_SEC: Final[int] = 60
_MAX_CONSUMED_NONCES: Final[int] = 2048


def get_desktop_token() -> str:
    """Return the configured per-launch desktop loopback token, or empty string when disabled."""
    return (os.environ.get("SECOND_BRAIN_DESKTOP_TOKEN") or "").strip()


def derive_session_cookie_value(desktop_token: str) -> str:
    """Derive a deterministic HMAC-SHA256 session cookie digest from the sidecar launch token."""
    return hmac.new(
        desktop_token.encode("utf-8"),
        b"second-brain-desktop-session:v1",
        hashlib.sha256,
    ).hexdigest()


def mint_desktop_auth_code(desktop_token: str, *, now_ts: int | None = None) -> str:
    """Mint a short-lived, single-use HMAC-signed launch code (`ts.nonce.sig`) for cookie exchange."""
    ts = int(time.time() if now_ts is None else now_ts)
    nonce = secrets.token_urlsafe(12)
    message = f"{ts}.{nonce}".encode("utf-8")
    sig = hmac.new(
        desktop_token.encode("utf-8"),
        b"second-brain-desktop-code:v1:" + message,
        hashlib.sha256,
    ).hexdigest()
    return f"{ts}.{nonce}.{sig}"


def verify_and_consume_desktop_auth_code(
    code: str,
    desktop_token: str,
    consumed_nonces: dict[str, float],
    *,
    ttl_sec: int = DEFAULT_AUTH_CODE_TTL_SEC,
    now_ts: float | None = None,
) -> bool:
    """Validate and consume a one-time desktop launch code within `ttl_sec`."""
    cleaned = (code or "").strip()
    if not cleaned or not desktop_token:
        return False

    parts = cleaned.split(".")
    if len(parts) != 3:
        return False
    ts_str, nonce, provided_sig = parts
    if not nonce or not provided_sig:
        return False

    try:
        issued_ts = int(ts_str)
    except ValueError:
        return False

    now = time.time() if now_ts is None else float(now_ts)
    expired_keys = [key for key, exp_ts in consumed_nonces.items() if exp_ts <= now]
    for key in expired_keys:
        consumed_nonces.pop(key, None)

    if abs(now - issued_ts) > float(ttl_sec):
        return False

    expected_sig = hmac.new(
        desktop_token.encode("utf-8"),
        b"second-brain-desktop-code:v1:" + f"{issued_ts}.{nonce}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(provided_sig, expected_sig):
        return False

    if nonce in consumed_nonces:
        return False

    if len(consumed_nonces) >= _MAX_CONSUMED_NONCES:
        oldest_key = min(consumed_nonces, key=lambda key: consumed_nonces[key])
        consumed_nonces.pop(oldest_key, None)

    consumed_nonces[nonce] = now + float(ttl_sec) + 15.0
    return True
