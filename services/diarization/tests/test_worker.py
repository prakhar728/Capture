"""Task #16 — DiariZen job-queue worker, GPU-independent (fakeredis + MockDiarizer + fake I/O).

Proves the worker's claim → fetch-audio → run_diarize → POST-callback → ack path, that a result
carries only {start,end,local_speaker} (identity-free, like every other capture surface), and the
durability/retry behavior: a handler exception leaves the job pending (reclaimable, not lost); a
crashed worker's pending entry is reclaimed by another and completes; a job that keeps failing is
dead-lettered after N attempts.
"""
import json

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
_IDENTITY_FIELDS = {"voiceprint_id", "name", "decision", "confidence"}


def _script():
    return [Segment(0.0, 1.0, "speaker0"), Segment(1.0, 2.0, "speaker1"), Segment(2.0, 3.0, "speaker0")]


@pytest.fixture
def r(monkeypatch):
    client = fakeredis.FakeStrictRedis(decode_responses=True)
    jobqueue.ensure_group(client)
    # decode is ffmpeg-backed → bypass with a fixed 3 s clip so the worker test is hermetic.
    monkeypatch.setattr(worker, "decode_to_mono", lambda _b: np.zeros(3 * SR, dtype=np.float32))
    return client


def _submit(client, *, audio_ref="http://conclave/api/diarize/audio/meet1",
            callback_url="http://conclave/api/diarize/result", authoritative="1"):
    """Mimic Conclave's producer: jobs:{id} hash + XADD."""
    import uuid
    job_id = uuid.uuid4().hex
    payload = {"session_id": "s1", "meeting_id": "meet1", "workspace": "ws1",
               "audio_ref": audio_ref, "callback_url": callback_url, "authoritative": authoritative}
    pj = json.dumps(payload)
    client.hset(f"jobs:{job_id}", mapping={"job_id": job_id, "type": "diarize", "status": "queued",
                                           "attempts": "0", "payload": pj})
    client.xadd(STREAM, {"job_id": job_id, "type": "diarize", "payload": pj})
    return job_id


def test_worker_processes_job_and_posts_identity_free_result(r):
    posted = {}
    fetched = {}

    def fake_fetch(ref):
        fetched["ref"] = ref
        return b"RIFFfakeaudio"

    def fake_post(url, job_id, segments, authoritative, *rest):  # *rest = elapsed, timings (POSTPASS-TIMING-WATERFALL)
        posted.update({"url": url, "job_id": job_id, "segments": segments, "authoritative": authoritative})

    job_id = _submit(r)
    msg_id, fields = jobqueue.read_new(r, count=8)[0]
    result = worker.process_job(fields, client=r, msg_id=msg_id,
                                diarizer=MockDiarizer(_script()), fetch=fake_fetch, post=fake_post)

    assert result == "done"
    assert fetched["ref"] == "http://conclave/api/diarize/audio/meet1"
    assert posted["job_id"] == job_id and posted["authoritative"] is True
    assert posted["url"] == "http://conclave/api/diarize/result"
    assert posted["segments"], "must post diarized segments"
    for s in posted["segments"]:
        assert set(s) == {"start", "end", "local_speaker"}      # identity-free wire shape
        assert not (_IDENTITY_FIELDS & set(s))
    assert r.hget(f"jobs:{job_id}", "status") == "done"
    assert r.xpending(STREAM, GROUP)["pending"] == 0            # acked


def test_worker_posts_true_decoded_audio_duration(r):
    """The result POST carries audio_sec = decoded samples / 16k (here: the fixture's 3 s clip) —
    NOT last-segment end. Trailing silence made the segment-end fallback under-report Conclave's
    diarizen RTF denominator (and None it when no segment survived)."""
    posted = {}

    def fake_post(url, job_id, segments, authoritative, elapsed=None, timings=None, audio_sec=None):
        posted.update({"audio_sec": audio_sec, "elapsed": elapsed})

    # Script ends at 2.0 s but the decoded clip is 3.0 s (1 s trailing silence).
    job_id = _submit(r)
    msg_id, fields = jobqueue.read_new(r, count=8)[0]
    result = worker.process_job(fields, client=r, msg_id=msg_id,
                                diarizer=MockDiarizer([Segment(0.0, 2.0, "speaker0")]),
                                fetch=lambda ref: b"RIFFfakeaudio", post=fake_post)

    assert result == "done"
    assert posted["audio_sec"] == pytest.approx(3.0)
    assert posted["elapsed"] is not None


def test_worker_exception_leaves_job_pending(r):
    def boom_fetch(ref):
        raise RuntimeError("audio endpoint down")

    job_id = _submit(r)
    msg_id, fields = jobqueue.read_new(r, count=8)[0]
    with pytest.raises(RuntimeError):
        worker.process_job(fields, client=r, msg_id=msg_id,
                           diarizer=MockDiarizer(_script()), fetch=boom_fetch, post=lambda *a: None)

    # NOT acked → still pending, reclaimable (no lost job).
    assert r.xpending(STREAM, GROUP)["pending"] == 1
    assert r.hget(f"jobs:{job_id}", "status") == "processing"


def test_worker_durability_reclaim_completes_after_crash(r):
    """Worker A claims then crashes (never acks). Worker B reclaims the stale pending entry and
    completes the job. Processed once-to-success, never lost."""
    posted = {}

    def fake_post(url, job_id, segments, authoritative, *rest):  # *rest = elapsed, timings (POSTPASS-TIMING-WATERFALL)
        posted["job_id"] = job_id

    job_id = _submit(r)
    # A claims, then dies before processing.
    a_msg_id, _ = jobqueue.read_new(r, consumer="workerA", count=8)[0]
    assert r.xpending(STREAM, GROUP)["pending"] == 1

    reclaimed = jobqueue.reclaim_stale(r, consumer="workerB", min_idle_ms=0)
    assert [m[0] for m in reclaimed] == [a_msg_id]
    b_msg_id, b_fields = reclaimed[0]
    worker.process_job(b_fields, client=r, msg_id=b_msg_id, diarizer=MockDiarizer(_script()),
                       fetch=lambda ref: b"RIFFaudio", post=fake_post)

    assert posted["job_id"] == job_id
    assert r.hget(f"jobs:{job_id}", "status") == "done"
    assert r.xpending(STREAM, GROUP)["pending"] == 0


def test_worker_dead_letters_after_max_attempts(r, monkeypatch):
    monkeypatch.setattr(config, "DIARIZE_JOBS_MAX_ATTEMPTS", 2)

    def boom_fetch(ref):
        raise RuntimeError("always down")

    job_id = _submit(r)
    msg_id, fields = jobqueue.read_new(r, count=8)[0]
    for _ in range(2):
        with pytest.raises(RuntimeError):
            worker.process_job(fields, client=r, msg_id=msg_id, diarizer=MockDiarizer(_script()),
                               fetch=boom_fetch, post=lambda *a: None)
    result = worker.process_job(fields, client=r, msg_id=msg_id, diarizer=MockDiarizer(_script()),
                                fetch=boom_fetch, post=lambda *a: None)

    assert result == "failed"
    assert r.hget(f"jobs:{job_id}", "status") == "failed"
    assert r.xlen(f"{STREAM}:dead") == 1
    assert r.xpending(STREAM, GROUP)["pending"] == 0     # acked away → stops cycling


def test_poll_once_drains_new_jobs(r):
    posted = []
    _submit(r)
    _submit(r)
    n = worker.poll_once(r, diarizer=MockDiarizer(_script()),
                         fetch=lambda ref: b"a", post=lambda *a: posted.append(a[1]))
    assert n == 2 and len(posted) == 2
    assert r.xpending(STREAM, GROUP)["pending"] == 0


def test_post_result_puts_audio_sec_in_the_wire_body(monkeypatch):
    """The JSON body (not just the process_job argument) carries audio_sec — the seam
    Conclave actually reads. Captured via a fake httpx.post."""
    import httpx

    captured = {}

    class _Resp:
        def raise_for_status(self):
            return None

    def fake_post(url, headers=None, json=None, timeout=None):
        captured.update(json)
        return _Resp()

    monkeypatch.setattr(httpx, "post", fake_post)
    worker.post_result("http://cb", "j1", [{"start": 0.0, "end": 1.0, "local_speaker": "s0"}],
                       True, elapsed=1.5, timings={"diarize_sec": 1.5}, audio_sec=3.0)
    assert captured["audio_sec"] == 3.0
    assert captured["elapsed"] == 1.5
