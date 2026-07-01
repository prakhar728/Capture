"""TASK-22 — per-user signed capture-stream token verifier + WS auth gate.

The verifier (diarization/stream_token.py) is a copy of Conclave's; we test the algorithm
locally by minting with the same secret, then assert accept/reject paths. We also assert the
WS auth gate accepts a freshly-minted valid token, rejects expired/wrong-ws/tampered, and
still accepts the legacy static token (back-compat).
"""
import base64
import hashlib
import hmac
import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import service
from diarization.base import Segment
from diarization.mock import MockDiarizer
from diarization import stream_token

SR = 16_000
TOKEN = "test-token"
SECRET = "test-shared-secret"


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _mint(ws: str, sub: str, exp: int, secret: str = SECRET) -> str:
    """Local minter mirroring Conclave's auth/capture_token.mint_stream_token."""
    payload = _b64url(json.dumps({"ws": ws, "sub": sub, "exp": exp}, separators=(",", ":")).encode())
    signing_input = f"v1.{payload}"
    sig = _b64url(hmac.new(secret.encode(), signing_input.encode(), hashlib.sha256).digest())
    return f"{signing_input}.{sig}"


@pytest.fixture(autouse=True)
def _secret(monkeypatch):
    monkeypatch.setenv("CAPTURE_STREAM_TOKEN_SECRET", SECRET)
    yield


# ── verifier unit tests ───────────────────────────────────────────────────

def test_verify_accepts_fresh_token():
    tok = _mint("ws1", "u1", int(time.time()) + 120)
    payload = stream_token.verify_stream_token(tok, expected_workspace="ws1")
    assert payload is not None and payload["sub"] == "u1"


def test_verify_rejects_expired():
    tok = _mint("ws1", "u1", int(time.time()) - 5)
    assert stream_token.verify_stream_token(tok, expected_workspace="ws1") is None


def test_verify_rejects_wrong_workspace():
    tok = _mint("ws1", "u1", int(time.time()) + 120)
    assert stream_token.verify_stream_token(tok, expected_workspace="ws2") is None


def test_verify_rejects_tampered_signature():
    tok = _mint("ws1", "u1", int(time.time()) + 120)
    assert stream_token.verify_stream_token(tok[:-2] + "XX", expected_workspace="ws1") is None


def test_verify_disabled_without_secret(monkeypatch):
    tok = _mint("ws1", "u1", int(time.time()) + 120)
    monkeypatch.delenv("CAPTURE_STREAM_TOKEN_SECRET", raising=False)
    assert stream_token.verify_stream_token(tok, expected_workspace="ws1") is None


# ── WS auth gate (end-to-end through the FastAPI surface) ──────────────────

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(service, "_TOKEN", TOKEN)
    monkeypatch.setattr(service, "_post_diarizer", None)
    monkeypatch.setattr(service, "build_diarizer",
                        lambda: MockDiarizer([Segment(0.0, 1.0, "speaker0")]))
    monkeypatch.setattr(service, "decode_to_mono", lambda _b: np.zeros(SR, dtype=np.float32))
    return TestClient(service.app)


def test_ws_accepts_signed_token(client):
    tok = _mint("wsX", "u1", int(time.time()) + 120)
    frame = (np.zeros(int(0.5 * SR), dtype=np.float32)).astype("<i2").tobytes()
    # A valid signed token for wsX opens the socket; we then close cleanly.
    with client.websocket_connect(f"/v1/diarize/stream?workspace=wsX&token={tok}") as ws:
        ws.send_bytes(frame)
        ws.send_bytes(b"")
        saw = False
        while True:
            m = ws.receive_json()
            if m.get("type") == "transcript":
                saw = True
                break
        assert saw


def test_ws_rejects_signed_token_wrong_workspace(client):
    # token minted for wsX but the connection claims wsY → closed 1008.
    tok = _mint("wsX", "u1", int(time.time()) + 120)
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect(f"/v1/diarize/stream?workspace=wsY&token={tok}") as ws:
            ws.receive_json()
    assert exc.value.code == 1008  # policy-violation close, not a hang on a wrongly-open gate


def test_ws_rejects_expired_signed_token(client):
    tok = _mint("wsX", "u1", int(time.time()) - 5)
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect(f"/v1/diarize/stream?workspace=wsX&token={tok}") as ws:
            ws.receive_json()
    assert exc.value.code == 1008


def test_ws_rejects_tampered_signed_token(client):
    tok = _mint("wsX", "u1", int(time.time()) + 120)
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect(f"/v1/diarize/stream?workspace=wsX&token={tok[:-2]}XX") as ws:
            ws.receive_json()
    assert exc.value.code == 1008


def test_ws_still_accepts_legacy_static_token(client):
    frame = (np.zeros(int(0.5 * SR), dtype=np.float32)).astype("<i2").tobytes()
    with client.websocket_connect(f"/v1/diarize/stream?workspace=anyws&token={TOKEN}") as ws:
        ws.send_bytes(frame)
        ws.send_bytes(b"")
        while True:
            m = ws.receive_json()
            if m.get("type") == "transcript":
                break


def test_inperson_ws_accepts_signed_token(client, monkeypatch):
    from diarization.publisher import InMemoryPublisher

    class _FakeASR:
        def transcribe(self, audio, sample_rate):
            return "hello"

    monkeypatch.setattr(service, "NearWhisperTranscriber", lambda: _FakeASR())
    monkeypatch.setattr(service, "RedisPublisher", lambda: InMemoryPublisher())
    monkeypatch.setattr(service.config, "CONCLAVE_AUDIO_CHUNK_URL", "")
    monkeypatch.setattr(service.config, "POSTPASS_URL", "")
    tok = _mint("wsZ", "u1", int(time.time()) + 120)
    frame = np.zeros(int(0.5 * SR), dtype=np.float32).astype("<i2").tobytes()
    with client.websocket_connect(f"/v1/inperson/stream?uid=m1&workspace=wsZ&token={tok}") as ws:
        for _ in range(3):
            ws.send_bytes(frame)
        ws.send_bytes(b"")
        while True:
            m = ws.receive_json()
            if m.get("type") == "done":
                break
