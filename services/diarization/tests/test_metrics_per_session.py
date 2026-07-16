"""Per-session metrics attribution (the un-pooling of rtf/lag) — behavior spec tests.

One diart process serves every concurrent WS session; before this change the rtf/lag
accumulators were process-global, so two simultaneous recorders produced one pooled,
meaningless series. Contract under test (`diarization.metrics`):

  - note_rtf / note_chunk_latency / note_buffered take `session=` and accumulate per key;
    "" (default) = unattributed → emitted WITHOUT a session dim (bench-tool compat).
  - drained samples for session S carry dims == {..., "session": S} and, when
    `session_started(S, workspace)` was called, workspace_id == that workspace.
  - lag_sec/lag_mean_sec = max/mean of the flush window's arrival→diarized latencies,
    reset per flush; buffered_audio_sec is the separate backlog proxy.
  - `rtf` = duration-weighted Σc/Σa over the last RTF_WINDOW_SEC only; rtf_p95/rtf_max
    keep the TAIL_WINDOW_SEC population (a spike 30s ago shows in max, not in rtf).
  - session_ended(S): the NEXT drain still emits S's pending samples, later drains don't
    (state dropped — no leak).
  - register_gauge(source, metric, fn): fn() sampled at EVERY drain.
  - event(..., workspace_id=, origin=, value_num=) lands those fields on the wire msg.
"""
from __future__ import annotations

import time

import pytest

from diarization import metrics


@pytest.fixture(autouse=True)
def _reset_metrics_state():
    """Isolate module state across tests (accumulators, context, gauges, lifecycle).
    _gauges is snapshot-restored, not cleared: service.py registers its gauge at
    module import, and wiping it would break later endpoint-level tests."""
    saved_gauges = dict(metrics._gauges)

    def wipe():
        metrics._ctx.clear()
        metrics._rtf.clear()
        metrics._lat.clear()
        metrics._buf.clear()
        metrics._session_ws.clear()
        metrics._ended.clear()
        metrics._gauges.clear()
        metrics._drain_window()
    wipe()
    yield
    wipe()
    metrics._gauges.update(saved_gauges)


def _samples(msgs, metric, source="diart"):
    return [m for m in msgs if m.get("kind") == "sample" and m.get("source") == source
            and m.get("metric") == metric]


def _for_session(msgs, metric, sid):
    got = [m for m in _samples(msgs, metric) if (m.get("dims") or {}).get("session") == sid]
    assert len(got) == 1, f"expected one {metric} for session {sid!r}, got {got!r}"
    return got[0]


# ── per-session attribution ────────────────────────────────────────────────────

def test_concurrent_sessions_emit_independent_rtf():
    """Two sessions with very different load must NOT pool: each drained rtf reflects
    only its own session's compute/audio, attributed via dims.session."""
    metrics.note_rtf(0.5, 1.0, session="fast")   # rtf 0.5
    metrics.note_rtf(2.0, 1.0, session="slow")   # rtf 2.0

    msgs = metrics._drain_window()
    assert _for_session(msgs, "rtf", "fast")["value"] == pytest.approx(0.5)
    assert _for_session(msgs, "rtf", "slow")["value"] == pytest.approx(2.0)
    # the pooled value (2.5/2.0 = 1.25) must appear nowhere
    assert all(m["value"] != pytest.approx(1.25) for m in _samples(msgs, "rtf"))


def test_unattributed_session_has_no_session_dim():
    """Default session '' keeps the legacy shape: no session key in dims."""
    metrics.note_rtf(0.8, 1.0)
    msgs = metrics._drain_window()
    [rtf] = _samples(msgs, "rtf")
    assert "session" not in (rtf.get("dims") or {})


def test_workspace_stamped_from_session_started():
    metrics.session_started("m1", workspace="ws-legal")
    metrics.note_rtf(0.6, 1.0, session="m1")
    metrics.note_chunk_latency(0.4, session="m1")

    msgs = metrics._drain_window()
    assert _for_session(msgs, "rtf", "m1")["workspace_id"] == "ws-legal"
    assert _for_session(msgs, "lag_sec", "m1")["workspace_id"] == "ws-legal"


def test_context_merges_with_session_dims():
    """Track-0 policy tags and session attribution coexist on one sample."""
    metrics.set_context("pol-A", "run-9")
    metrics.note_rtf(0.7, 1.0, session="m1")
    msgs = metrics._drain_window()
    dims = _for_session(msgs, "rtf", "m1")["dims"]
    assert dims == {"policy": "pol-A", "run": "run-9", "session": "m1"}


# ── lag (arrival→diarized) + buffered backlog ─────────────────────────────────

def test_lag_is_max_and_mean_of_chunk_latencies_reset_per_flush():
    for v in (0.2, 1.4, 0.5):
        metrics.note_chunk_latency(v, session="m1")
    msgs = metrics._drain_window()
    assert _for_session(msgs, "lag_sec", "m1")["value"] == pytest.approx(1.4)
    assert _for_session(msgs, "lag_mean_sec", "m1")["value"] == pytest.approx((0.2 + 1.4 + 0.5) / 3)
    # window resets: a quiet next flush emits no lag for the session
    again = metrics._drain_window()
    assert _samples(again, "lag_sec") == []


def test_buffered_audio_is_its_own_metric():
    """The old qsize×chunk_sec backlog proxy survives as buffered_audio_sec —
    distinct from lag_sec (which now includes in-flight compute)."""
    metrics.note_buffered(3.5, session="m1")
    metrics.note_buffered(1.0, session="m1")
    msgs = metrics._drain_window()
    assert _for_session(msgs, "buffered_audio_sec", "m1")["value"] == pytest.approx(3.5)  # max
    assert _samples(msgs, "lag_sec") == []


# ── rtf window vs tail window ─────────────────────────────────────────────────

def test_rtf_excludes_old_entries_but_tail_keeps_them():
    """A slow burst 30s ago is outside the 10s rtf window (rtf reads current load)
    but inside the 60s tail (rtf_max still shows the worst second)."""
    now = time.monotonic()
    metrics._rtf["m1"] = [
        (now - 30.0, 5.0, 1.0),   # old spike: bucket rtf 5.0
        (now - 2.0, 0.25, 0.5),   # current load: rtf 0.5
        (now - 1.0, 0.25, 0.5),
    ]
    msgs = metrics._drain_window()
    assert _for_session(msgs, "rtf", "m1")["value"] == pytest.approx(0.5)
    assert _for_session(msgs, "rtf_max", "m1")["value"] == pytest.approx(5.0)


def test_entries_older_than_tail_window_are_pruned():
    now = time.monotonic()
    metrics._rtf["m1"] = [(now - metrics.TAIL_WINDOW_SEC - 5.0, 9.0, 1.0)]
    msgs = metrics._drain_window()
    assert _samples(msgs, "rtf") == []
    assert metrics._rtf["m1"] == []


# ── session teardown ──────────────────────────────────────────────────────────

def test_session_ended_emits_final_window_then_drops_state():
    metrics.session_started("m1", workspace="ws1")
    metrics.note_rtf(0.9, 1.0, session="m1")
    metrics.session_ended("m1")

    final = metrics._drain_window()                       # final drain still carries m1
    assert _for_session(final, "rtf", "m1")["value"] == pytest.approx(0.9)

    assert "m1" not in metrics._rtf and "m1" not in metrics._session_ws
    assert _samples(metrics._drain_window(), "rtf") == []  # nothing lingers


# ── gauges ────────────────────────────────────────────────────────────────────

def test_registered_gauge_sampled_every_drain():
    live = {"n": 2}
    metrics.register_gauge("diart", "active_sessions", lambda: live["n"])
    [g1] = _samples(metrics._drain_window(), "active_sessions")
    assert g1["value"] == pytest.approx(2.0)
    live["n"] = 0
    [g2] = _samples(metrics._drain_window(), "active_sessions")
    assert g2["value"] == pytest.approx(0.0)   # 0 still EMITS — freshness is the liveness signal


def test_broken_gauge_does_not_kill_the_drain():
    metrics.register_gauge("diart", "active_sessions", lambda: 1 / 0)
    metrics.note_rtf(0.5, 1.0, session="m1")
    msgs = metrics._drain_window()   # must not raise
    assert _samples(msgs, "rtf")


# ── events carry analytics_events columns ─────────────────────────────────────

def test_event_carries_workspace_origin_and_value():
    metrics.event("recording_started", meta={"uid": "m1"},
                  workspace_id="ws1", origin="in_person")
    metrics.event("recording_stopped", meta={"uid": "m1"},
                  workspace_id="ws1", origin="in_person", value_num=123.4)
    msgs = [m for m in metrics._drain_window() if m.get("kind") == "event"]
    start = next(m for m in msgs if m["event_type"] == "recording_started")
    stop = next(m for m in msgs if m["event_type"] == "recording_stopped")
    assert start["workspace_id"] == "ws1" and start["origin"] == "in_person"
    assert "value_num" not in start
    assert stop["value_num"] == pytest.approx(123.4)
