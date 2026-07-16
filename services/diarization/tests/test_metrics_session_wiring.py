"""Endpoint-level wiring of per-session metrics on /v1/inperson/stream.

Drives the real WS endpoint (MockDiarizer, fake ASR/publisher) and asserts the metric
side-effects the dashboard depends on:

  - a full session emits recording_started + recording_stopped events with
    workspace_id/origin=in_person (the "recordings today" ground truth);
  - rtf/lag samples are attributed to the session uid (dims.session);
  - the FIRST diarize call of a fresh session is excluded from rtf (JIT warm-up skew);
  - the active_sessions gauge reads 0 after finalize (sessions evicted).
"""
from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

import service
from diarization import metrics
from diarization.base import Segment
from diarization.mock import MockDiarizer

SR = 16_000
TOKEN = "test-token"


@pytest.fixture(autouse=True)
def _reset_metrics_state():
    def wipe():
        metrics._ctx.clear()
        metrics._rtf.clear()
        metrics._lat.clear()
        metrics._buf.clear()
        metrics._session_ws.clear()
        metrics._ended.clear()
        metrics._drain_window()
    wipe()
    yield
    wipe()


@pytest.fixture
def client(monkeypatch):
    from diarization.publisher import InMemoryPublisher

    # The endpoint starts the periodic flusher, whose CANCELLATION (portal teardown)
    # runs a final drain — racing these assertions. Tests drain manually instead.
    monkeypatch.setattr(metrics, "ensure_flusher", lambda: None)
    monkeypatch.setattr(service, "_TOKEN", TOKEN)
    monkeypatch.setattr(service, "build_diarizer",
                        lambda: MockDiarizer([Segment(0.0, 1.0, "speaker0")]))
    monkeypatch.setattr(service, "NearWhisperTranscriber",
                        lambda: type("A", (), {"transcribe": lambda self, a, sr: "hi"})())
    monkeypatch.setattr(service, "RedisPublisher", lambda: InMemoryPublisher())
    monkeypatch.setattr(service.config, "CONCLAVE_AUDIO_CHUNK_URL", "")
    monkeypatch.setattr(service.config, "POSTPASS_URL", "")
    return TestClient(service.app)


def _run_session(client, uid: str, frames: int = 6) -> None:
    frame = np.zeros(int(0.5 * SR), dtype=np.float32).astype("<i2").tobytes()
    with client.websocket_connect(f"/v1/inperson/stream?uid={uid}&workspace=ws1&token={TOKEN}") as ws:
        for _ in range(frames):
            ws.send_bytes(frame)
        ws.send_bytes(b"")
        while ws.receive_json().get("type") != "done":
            pass


def test_session_emits_start_and_stop_events(client):
    _run_session(client, "evt1")
    msgs = metrics._drain_window()
    events = {m["event_type"]: m for m in msgs if m.get("kind") == "event"}
    assert "recording_started" in events and "recording_stopped" in events
    for e in (events["recording_started"], events["recording_stopped"]):
        assert e["workspace_id"] == "ws1"
        assert e["origin"] == "in_person"
        assert e["meta"]["uid"] == "evt1"
    assert events["recording_stopped"]["value_num"] > 0   # session duration


def test_rtf_and_lag_attributed_to_session(client):
    _run_session(client, "attr1")
    msgs = metrics._drain_window()
    rtf = [m for m in msgs if m.get("metric") == "rtf"]
    lag = [m for m in msgs if m.get("metric") == "lag_sec"]
    assert rtf and lag
    assert all((m.get("dims") or {}).get("session") == "attr1" for m in rtf + lag)
    assert all(m.get("workspace_id") == "ws1" for m in rtf + lag)


def test_first_diarize_call_excluded_from_rtf(client):
    """6 frames in, 5 rtf entries: the fresh session's first call (JIT warm-up) is skipped.
    Latency (lag) still counts ALL 6 — warm-up delay is real user-visible lag."""
    _run_session(client, "warm1", frames=6)
    assert len(metrics._rtf.get("warm1", [])) == 5
    assert len([m for m in metrics._drain_window() if m.get("metric") == "lag_mean_sec"]) == 1


def test_active_sessions_gauge_zero_after_finalize(client):
    _run_session(client, "gauge1")
    msgs = metrics._drain_window()
    gauges = [m for m in msgs if m.get("metric") == "active_sessions"]
    assert len(gauges) == 1
    assert gauges[0]["value"] == pytest.approx(0.0)
    assert gauges[0]["source"] == "diart"


def test_lag_includes_queue_wait_not_just_compute(client, monkeypatch):
    """lag_sec is measured from WS ARRIVAL (reader enqueue), so chunks that sit in the
    queue behind a slow diarizer report queue-wait + compute — not compute alone.

    A diarizer sleeping ~80ms per frame while 6 frames arrive back-to-back makes the
    last chunk wait ~0.4s; a compute-only regression (stamping arrival at DEQUEUE)
    would cap every latency near 0.08s. Assert the max well above that."""
    import time as _time

    class _SlowDiarizer(MockDiarizer):
        def feed(self, chunk, sr):
            _time.sleep(0.08)
            return super().feed(chunk, sr)

    monkeypatch.setattr(service, "build_diarizer", lambda: _SlowDiarizer([Segment(0.0, 1.0, "s0")]))
    _run_session(client, "slowq", frames=6)
    msgs = metrics._drain_window()
    lag = [m for m in msgs if m.get("metric") == "lag_sec"]
    assert lag, "expected a lag_sec sample"
    assert lag[0]["value"] >= 0.2, (
        f"lag_sec {lag[0]['value']:.3f}s looks compute-only — queue wait is not being counted"
    )
