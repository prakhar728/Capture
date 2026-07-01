"""Stateless, signed, short-lived capture-stream token verifier (TASK-22, Android bridge).

Conclave mints these (GET /api/capture/stream-token, behind its session cookie); this
service verifies them on the WebSocket auth gate using a SHARED secret — no shared store,
no callback. This is a COPY of Conclave's auth/capture_token.py verifier — keep the wire
format and algorithm IDENTICAL in both repos.

Wire format:

    token         = "v1." + b64url(payload_json) + "." + b64url(sig)
    signing_input = "v1." + b64url(payload_json)        # everything before the last dot
    sig           = HMAC_SHA256(secret, signing_input.encode())
    payload_json  = compact JSON: {"ws": <workspace>, "sub": <user_id>, "exp": <unix_seconds>}

- Secret: env CAPTURE_STREAM_TOKEN_SECRET. If unset, the signed path is DISABLED
  (verify returns None) — we never verify with an empty secret.
- b64url = urlsafe base64, '=' padding stripped; padding recomputed on decode.
- Signature compare is constant-time (hmac.compare_digest).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from typing import Optional

_SECRET_ENV = "CAPTURE_STREAM_TOKEN_SECRET"
_VERSION = "v1"


def _secret() -> bytes:
    return os.environ.get(_SECRET_ENV, "").encode("utf-8")


def _b64url_decode(s: str) -> bytes:
    pad = "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode(s + pad)


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _sign(signing_input: str, secret: bytes) -> str:
    sig = hmac.new(secret, signing_input.encode("utf-8"), hashlib.sha256).digest()
    return _b64url_encode(sig)


def verify_stream_token(
    token: str,
    expected_workspace: str,
    now: Optional[int] = None,
) -> Optional[dict]:
    """Verify a token: signature OK, not expired, ws matches `expected_workspace`.

    Returns the decoded payload dict on success, else None. Disabled (returns None)
    when CAPTURE_STREAM_TOKEN_SECRET is unset. `now` (unix seconds) is injectable for tests.
    """
    secret = _secret()
    if not secret or not token:
        return None
    parts = token.split(".")
    if len(parts) != 3:
        return None
    version, payload_b64, sig = parts
    if version != _VERSION:
        return None
    signing_input = f"{version}.{payload_b64}"
    expected_sig = _sign(signing_input, secret)
    if not hmac.compare_digest(sig, expected_sig):
        return None
    try:
        payload = json.loads(_b64url_decode(payload_b64))
    except (ValueError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("ws") != expected_workspace:
        return None
    exp = payload.get("exp")
    if not isinstance(exp, (int, float)):
        return None
    current = int(time.time()) if now is None else int(now)
    if current >= int(exp):
        return None
    return payload
