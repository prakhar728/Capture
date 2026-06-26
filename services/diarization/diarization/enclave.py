"""Dstack (Phala TEE) attestation for the diarization service — quote only, no sealing.

Ported from FPM-diarizen-prod `fpm/enclave.py`, reduced to attestation. capture's diarization box is
**stateless** — it holds no voiceprints and no store, so there is no sealed key to derive (the donor's
`get_sealed_key` is dropped). A client (Conclave) fetches `get_attestation_quote()` and verifies this
CVM is the real, unmodified diarization enclave before routing audio to it.

Outside a TEE (IN_TEE != "true") or when the dstack agent is unreachable, returns a tagged stub so
local dev and tests stay up.
"""
from __future__ import annotations

import hashlib
import logging
import os

logger = logging.getLogger(__name__)

IN_TEE = os.environ.get("IN_TEE", "false").lower() == "true"
_DSTACK_ENDPOINT = os.environ.get("DSTACK_AGENT_URL") or None

_client = None
_client_init_failed = False


def _get_client():
    """Lazy-init a single DstackClient; cache success and failure separately."""
    global _client, _client_init_failed
    if _client is not None or _client_init_failed:
        return _client
    try:
        from dstack_sdk import DstackClient

        _client = DstackClient(_DSTACK_ENDPOINT) if _DSTACK_ENDPOINT else DstackClient()
    except Exception as e:  # noqa: BLE001 — any SDK/socket error → graceful stub mode
        logger.warning("dstack client init failed: %s", e)
        _client_init_failed = True
        _client = None
    return _client


def get_attestation_quote(nonce: str = "") -> str:
    """Hex-encoded TDX quote from the dstack agent; tagged stub outside the TEE."""
    if not IN_TEE:
        return "stub_attestation_quote_not_in_tee"
    client = _get_client()
    if client is None:
        return "stub_attestation_quote_dstack_unreachable"
    try:
        return client.get_quote(_normalize_report_data(nonce)).quote
    except Exception as e:  # noqa: BLE001
        logger.warning("dstack get_quote failed: %s", e)
        return "stub_attestation_quote_dstack_unreachable"


def _normalize_report_data(nonce: str) -> bytes:
    """Pack a nonce into <=64 bytes for TDX report_data (empty -> 32 zero bytes)."""
    raw = nonce.encode("utf-8") if nonce else b""
    if not raw:
        return b"\x00" * 32
    return hashlib.sha256(raw).digest() if len(raw) > 64 else raw
