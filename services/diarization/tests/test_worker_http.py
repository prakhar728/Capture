"""Task #16 — HTTP-fronted claim transport (Option A), GPU-independent.

Proves the off-CVM worker path: an already-claimed job runs fetch-audio → run_diarize → POST-result
with a live lease heartbeat, posts identity-free segments, and that a fetch failure propagates (so the
server-side reclaimer re-offers it) without ever posting a result. The Redis-side bookkeeping
(attempts / processing / ack) is the SERVER's job here, so this side touches no Redis at all.
"""
import numpy as np
import pytest

import worker
from diarization import config
from diarization.base import Segment
from diarization.mock import MockDiarizer

SR = 16_000
_IDENTITY_FIELDS = {"voiceprint_id", "name", "decision", "confidence"}


def _script():
    return [Segment(0.0, 1.0, "speaker0"), Segment(1.0, 2.0, "speaker1"), Segment(2.0, 3.0, "speaker0")]


@pytest.fixture(autouse=True)
def _fast_heartbeat(monkeypatch):
    # decode is ffmpeg-backed → bypass with a fixed clip so the test is hermetic + offline.
    monkeypatch.setattr(worker, "decode_to_mono", lambda _b: np.zeros(3 * SR, dtype=np.float32))
    # keep the heartbeat interval long so the background thread never actually fires mid-test.
    monkeypatch.setattr(config, "DIARIZE_HEARTBEAT_SEC", 1000.0)


def _job(audio_ref="https://c/api/diarize/audio/m1",
         callback_url="https://c/api/diarize/result", authoritative="1"):
    return {"job_id": "j1", "msg_id": "1-0",
            "payload": {"session_id": "s1", "meeting_id": "m1", "workspace": "ws1",
                        "audio_ref": audio_ref, "callback_url": callback_url,
                        "authoritative": authoritative}}


def test_http_job_runs_and_posts_identity_free_result():
    posted, fetched = {}, {}

    def fake_fetch(ref):
        fetched["ref"] = ref
        return b"RIFFfakeaudio"

    def fake_post(url, job_id, segments, authoritative, elapsed=None, timings=None, audio_sec=None):
        posted.update({"url": url, "job_id": job_id, "segments": segments,
                       "authoritative": authoritative, "elapsed": elapsed})

    result = worker.process_http_job(_job(), base_url="https://c/api/diarize/jobs",
                                     diarizer=MockDiarizer(_script()), fetch=fake_fetch,
                                     post=fake_post, heartbeat=lambda *a: None)

    assert result == "done"
    assert fetched["ref"] == "https://c/api/diarize/audio/m1"
    assert posted["job_id"] == "j1" and posted["authoritative"] is True
    assert posted["url"] == "https://c/api/diarize/result"
    assert posted["segments"], "must post diarized segments"
    for s in posted["segments"]:
        assert set(s) == {"start", "end", "local_speaker"}      # identity-free wire shape
        assert not (_IDENTITY_FIELDS & set(s))


def test_http_job_honours_authoritative_false():
    posted = {}
    worker.process_http_job(_job(authoritative="0"), base_url="https://c/api/diarize/jobs",
                            diarizer=MockDiarizer(_script()),
                            fetch=lambda ref: b"a",
                            post=lambda u, j, s, a, e=None, t=None, d=None: posted.update(authoritative=a),
                            heartbeat=lambda *a: None)
    assert posted["authoritative"] is False


def test_http_job_skips_when_payload_incomplete():
    posted = {}
    job = _job()
    job["payload"].pop("callback_url")
    result = worker.process_http_job(job, base_url="https://c/api/diarize/jobs",
                                     diarizer=MockDiarizer(_script()),
                                     fetch=lambda ref: b"a",
                                     post=lambda *a: posted.update(called=True),
                                     heartbeat=lambda *a: None)
    assert result == "skipped"
    assert not posted, "must not post a result for a malformed job"


def test_http_job_fetch_failure_propagates_and_never_posts():
    """A fetch error must raise (→ caller leaves it for server reclaim) and post nothing."""
    posted = {}

    def boom_fetch(ref):
        raise RuntimeError("audio endpoint down")

    with pytest.raises(RuntimeError):
        worker.process_http_job(_job(), base_url="https://c/api/diarize/jobs",
                                diarizer=MockDiarizer(_script()), fetch=boom_fetch,
                                post=lambda *a: posted.update(called=True),
                                heartbeat=lambda *a: None)
    assert not posted, "no result on failure → server reclaim re-offers the job"
