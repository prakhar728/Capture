"""POSTPASS-TIMING-WATERFALL (T2) — pins the per-stage timing capture in the diarization worker.

Two layers:
  * `_stage_timings` is PURE — tested directly with fixed numbers (no clocks, no I/O): rounding,
    queue_wait math, negative clamp, and the omit-when-absent / omit-when-malformed contract.
  * The wiring (`post_result`, `process_job`, `process_http_job`) is driven with a `post` fake that
    records the 6th positional arg (timings), proving the worker actually builds + forwards the
    waterfall and that `queue_wait_sec` presence tracks whether the payload carried `enqueued_at`.
"""
import json
import uuid

import fakeredis
import numpy as np
import pytest

import worker
from diarization import config, jobqueue
from diarization.base import Segment
from diarization.mock import MockDiarizer

SR = 16_000
STREAM = config.DIARIZE_JOBS_STREAM
GROUP = config.DIARIZE_JOBS_GROUP


def _script():
    return [Segment(0.0, 1.0, "speaker0"), Segment(1.0, 2.0, "speaker1")]


# ── _stage_timings: PURE unit tests ───────────────────────────────────────────

def test_stage_timings_durations_rounded_3dp():
    t = worker._stage_timings(None, fetch_sec=1.23456, decode_sec=0.98765,
                              diarize_sec=42.0009, claim_wall=1000.0)
    assert t["fetch_sec"] == 1.235
    assert t["decode_sec"] == 0.988
    assert t["diarize_sec"] == 42.001


def test_stage_timings_queue_wait_from_enqueued_at():
    # claim_wall 1000.0, enqueued_at 997.5 → 2.5 s in queue
    t = worker._stage_timings(997.5, fetch_sec=0.1, decode_sec=0.2, diarize_sec=0.3,
                              claim_wall=1000.0)
    assert t["queue_wait_sec"] == 2.5


def test_stage_timings_queue_wait_rounded_3dp():
    t = worker._stage_timings(997.123456, fetch_sec=0.0, decode_sec=0.0, diarize_sec=0.0,
                              claim_wall=1000.0)
    assert t["queue_wait_sec"] == 2.877  # 2.876544 → 2.877


def test_stage_timings_negative_queue_wait_clamped_to_zero():
    # clock skew: enqueued_at is AFTER claim_wall → raw would be -1.5; must clamp to 0.0
    t = worker._stage_timings(1001.5, fetch_sec=0.0, decode_sec=0.0, diarize_sec=0.0,
                              claim_wall=1000.0)
    assert t["queue_wait_sec"] == 0.0


def test_stage_timings_enqueued_at_none_omits_queue_wait():
    t = worker._stage_timings(None, fetch_sec=0.1, decode_sec=0.2, diarize_sec=0.3,
                              claim_wall=1000.0)
    assert "queue_wait_sec" not in t
    assert set(t) == {"fetch_sec", "decode_sec", "diarize_sec"}


def test_stage_timings_malformed_enqueued_at_omits_queue_wait_no_raise():
    for bad in ("not-a-number", [], {}, object()):
        t = worker._stage_timings(bad, fetch_sec=0.1, decode_sec=0.2, diarize_sec=0.3,
                                  claim_wall=1000.0)
        assert "queue_wait_sec" not in t
        assert t["fetch_sec"] == 0.1  # durations still present


def test_stage_timings_numeric_string_enqueued_at_is_accepted():
    # float() coerces a numeric string → queue_wait computed
    t = worker._stage_timings("997.5", fetch_sec=0.0, decode_sec=0.0, diarize_sec=0.0,
                              claim_wall=1000.0)
    assert t["queue_wait_sec"] == 2.5


# ── post_result: timings hits the wire only when truthy ───────────────────────

def test_post_result_includes_timings_body_only_when_truthy(monkeypatch):
    sent = {}

    class _Resp:
        def raise_for_status(self):
            pass

    def fake_httpx_post(url, headers=None, json=None, timeout=None):
        sent["body"] = json
        return _Resp()

    import httpx
    monkeypatch.setattr(httpx, "post", fake_httpx_post)

    worker.post_result("http://cb", "j1", [], True, 1.0, {"fetch_sec": 0.1})
    assert sent["body"]["timings"] == {"fetch_sec": 0.1}

    worker.post_result("http://cb", "j1", [], True, 1.0, None)
    assert "timings" not in sent["body"]


# ── wiring: process_job forwards timings as the 6th positional arg ─────────────

@pytest.fixture
def r(monkeypatch):
    client = fakeredis.FakeStrictRedis(decode_responses=True)
    jobqueue.ensure_group(client)
    monkeypatch.setattr(worker, "decode_to_mono", lambda _b: np.zeros(3 * SR, dtype=np.float32))
    return client


def _submit(client, *, enqueued_at=None):
    job_id = uuid.uuid4().hex
    payload = {"session_id": "s1", "meeting_id": "meet1", "workspace": "ws1",
               "audio_ref": "http://conclave/api/diarize/audio/meet1",
               "callback_url": "http://conclave/api/diarize/result", "authoritative": "1"}
    if enqueued_at is not None:
        payload["enqueued_at"] = enqueued_at
    pj = json.dumps(payload)
    client.hset(f"jobs:{job_id}", mapping={"job_id": job_id, "type": "diarize", "status": "queued",
                                           "attempts": "0", "payload": pj})
    client.xadd(STREAM, {"job_id": job_id, "type": "diarize", "payload": pj})
    return job_id


def _recording_post():
    """A post fake that records the 6th positional arg (timings)."""
    rec = {}

    def fake_post(url, job_id, segments, authoritative, elapsed=None, timings=None, audio_sec=None):
        rec["timings"] = timings
        rec["elapsed"] = elapsed

    return rec, fake_post


def _drive(client, post):
    msg_id, fields = jobqueue.read_new(client, count=8)[0]
    return worker.process_job(fields, client=client, msg_id=msg_id,
                              diarizer=MockDiarizer(_script()),
                              fetch=lambda ref: b"RIFFfakeaudio", post=post)


def test_process_job_forwards_timings_with_queue_wait_when_enqueued_at_present(r):
    rec, post = _recording_post()
    _submit(r, enqueued_at=1.0)  # ancient epoch → claim_wall - 1.0 is large & positive
    assert _drive(r, post) == "done"

    t = rec["timings"]
    assert t is not None, "process_job must build and forward a timings dict (6th positional arg)"
    assert set(t) == {"fetch_sec", "decode_sec", "diarize_sec", "queue_wait_sec"}
    assert t["queue_wait_sec"] > 0


def test_process_job_omits_queue_wait_when_no_enqueued_at(r):
    rec, post = _recording_post()
    _submit(r)  # no enqueued_at in payload
    _drive(r, post)

    t = rec["timings"]
    assert t is not None
    assert set(t) == {"fetch_sec", "decode_sec", "diarize_sec"}
    assert "queue_wait_sec" not in t  # omitted: producer didn't stamp it


# ── wiring: process_http_job forwards timings too ─────────────────────────────

def test_process_http_job_forwards_timings_with_queue_wait(monkeypatch):
    monkeypatch.setattr(worker, "decode_to_mono", lambda _b: np.zeros(3 * SR, dtype=np.float32))
    rec, post = _recording_post()
    job = {"job_id": "j1", "payload": {
        "audio_ref": "http://conclave/audio", "callback_url": "http://conclave/result",
        "workspace": "ws1", "authoritative": "1", "enqueued_at": 1.0}}

    result = worker.process_http_job(job, base_url="http://x", diarizer=MockDiarizer(_script()),
                                     fetch=lambda ref: b"RIFF", post=post,
                                     heartbeat=lambda *a, **k: None)

    assert result == "done"
    t = rec["timings"]
    assert set(t) == {"fetch_sec", "decode_sec", "diarize_sec", "queue_wait_sec"}
    assert t["queue_wait_sec"] > 0
