"""FastAPI surface: POST /v1/diarize + WS /v1/diarize/stream, both identity-free.

Uses the deterministic MockDiarizer (no torch, no ffmpeg) by monkeypatching the engine factory and the
audio decoder, so the wire contract is tested in the torch-free env. The point under test is the same
as test_diarize_only: every payload that leaves this service is {start,end,local_speaker} — never
identity — and auth is enforced.
"""
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

import service
from diarization.base import Segment
from diarization.mock import MockDiarizer

SR = 16_000
TOKEN = "test-token"
_IDENTITY_FIELDS = {"voiceprint_id", "name", "decision", "confidence"}


def _script():
    return [Segment(0.0, 1.0, "speaker0"), Segment(1.0, 2.0, "speaker1"), Segment(2.0, 3.0, "speaker0")]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(service, "_TOKEN", TOKEN)
    monkeypatch.setattr(service, "_post_diarizer", None)  # reset the lazy singleton
    monkeypatch.setattr(service, "build_diarizer", lambda mode="live": MockDiarizer(_script()))
    # POST decodes the upload via ffmpeg — bypass it with a fixed 3 s clip so the test is hermetic.
    monkeypatch.setattr(service, "decode_to_mono", lambda _bytes: np.zeros(3 * SR, dtype=np.float32))
    return TestClient(service.app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_attestation_stub_off_tee(client):
    r = client.get("/attestation")
    assert r.status_code == 200 and r.json()["quote"].startswith("stub_attestation")


def test_post_requires_token(client):
    r = client.post("/v1/diarize", files={"file": ("m.wav", b"RIFFstub", "audio/wav")})
    assert r.status_code == 401


def test_post_diarize_emits_three_field_segments(client):
    r = client.post("/v1/diarize", headers={"Authorization": f"Bearer {TOKEN}"},
                    files={"file": ("m.wav", b"RIFFstub", "audio/wav")}, data={"workspace": "ws1"})
    assert r.status_code == 200
    # heartbeat NDJSON: parse the last non-blank line
    last = [ln for ln in r.text.splitlines() if ln.strip()][-1]
    payload = json.loads(last)
    assert payload["segments"]
    for s in payload["segments"]:
        assert set(s) == {"start", "end", "local_speaker"}
        assert not (_IDENTITY_FIELDS & set(s))
    assert [s["local_speaker"] for s in payload["segments"]] == ["speaker0", "speaker1", "speaker0"]


def test_wav_bytes_roundtrips_a_wav_header(client):
    audio = (np.sin(np.linspace(0, 10, SR)) * 0.5).astype(np.float32)
    blob = service._wav_bytes(audio, SR)
    assert blob[:4] == b"RIFF" and blob[8:12] == b"WAVE"   # valid WAV container for the post box


def test_trigger_postpass_schedules_when_url_set(monkeypatch):
    # the meeting-end live→post handoff must fire when CAPTURE_POSTPASS_URL is set (kills "no-op" mutation)
    monkeypatch.setattr(service.config, "POSTPASS_URL", "http://post-box")
    scheduled = []
    monkeypatch.setattr(service.asyncio, "create_task", lambda coro: (scheduled.append(coro), coro.close()))
    service.trigger_postpass(np.ones(1000, dtype=np.float32), "ws1", SR)
    assert len(scheduled) == 1


def test_trigger_postpass_noop_when_url_unset(monkeypatch):
    monkeypatch.setattr(service.config, "POSTPASS_URL", "")
    called = []
    monkeypatch.setattr(service.asyncio, "create_task", lambda coro: (called.append(1), coro.close()))
    service.trigger_postpass(np.ones(1000, dtype=np.float32), "ws1", SR)
    assert not called


def test_trigger_postpass_noop_on_empty_recording(monkeypatch):
    monkeypatch.setattr(service.config, "POSTPASS_URL", "http://post-box")
    called = []
    monkeypatch.setattr(service.asyncio, "create_task", lambda coro: (called.append(1), coro.close()))
    service.trigger_postpass(np.zeros(0, dtype=np.float32), "ws1", SR)
    assert not called


def test_ws_rejects_bad_token(client):
    with pytest.raises(Exception):
        with client.websocket_connect("/v1/diarize/stream?token=wrong") as ws:
            ws.receive_json()


def test_inperson_ws_publishes_speaker_attributed_then_done(client, monkeypatch):
    from diarization.publisher import InMemoryPublisher

    class _FakeASR:
        def transcribe(self, audio, sample_rate, span=None):
            return "hello"

    pub = InMemoryPublisher()
    monkeypatch.setattr(service, "NearWhisperTranscriber", lambda: _FakeASR())
    monkeypatch.setattr(service, "RedisPublisher", lambda: pub)
    monkeypatch.setattr(service.config, "CONCLAVE_AUDIO_CHUNK_URL", "")   # skip upload in the unit test
    monkeypatch.setattr(service.config, "POSTPASS_URL", "")               # skip handoff
    frame = np.zeros(int(0.5 * SR), dtype=np.float32).astype("<i2").tobytes()
    with client.websocket_connect(f"/v1/inperson/stream?uid=m1&workspace=ws1&token={TOKEN}") as ws:
        for _ in range(6):
            ws.send_bytes(frame)
        ws.send_bytes(b"")
        msgs = []
        while True:
            m = ws.receive_json()
            msgs.append(m)
            if m.get("type") == "done":
                break
    segs = [m for m in msgs if m.get("type") != "done"]
    assert segs, "expected published in-person segments"
    for s in segs:
        assert s["speaker"] in ("speaker0", "speaker1")     # local_speaker, not a name
        assert not (_IDENTITY_FIELDS & set(s))
    assert pub.published, "segments must hit the Redis publisher"


def test_inperson_recording_file_deleted_after_finalize(client, monkeypatch, tmp_path):
    """DS2: the ephemeral on-disk recording (<RECORDING_DIR>/<uid>.pcm) is DELETED at finalize (Stop path),
    regardless of the save choice — so it never accumulates on disk."""
    from diarization.publisher import InMemoryPublisher

    monkeypatch.setattr(service.config, "RECORDING_DIR", str(tmp_path))   # InPersonSession reads this in __init__
    monkeypatch.setattr(service, "NearWhisperTranscriber",
                        lambda: type("A", (), {"transcribe": lambda self, a, sr, span=None: "hi"})())
    monkeypatch.setattr(service, "RedisPublisher", lambda: InMemoryPublisher())
    monkeypatch.setattr(service.config, "CONCLAVE_AUDIO_CHUNK_URL", "")
    monkeypatch.setattr(service.config, "POSTPASS_URL", "")
    frame = np.zeros(int(0.5 * SR), dtype=np.float32).astype("<i2").tobytes()
    uid = "recdel"
    with client.websocket_connect(f"/v1/inperson/stream?uid={uid}&workspace=ws1&token={TOKEN}") as ws:
        for _ in range(6):
            ws.send_bytes(frame)
        ws.send_bytes(b"")
        while ws.receive_json().get("type") != "done":
            pass
    assert not (tmp_path / f"{uid}.pcm").exists(), "ephemeral recording must be deleted at finalize"


def _run_inperson_ws(client, monkeypatch, query: str):
    """Drive a full in-person WS session, recording upload/notify calls (Task #30)."""
    from diarization.publisher import InMemoryPublisher

    monkeypatch.setattr(service, "NearWhisperTranscriber", lambda: type(
        "A", (), {"transcribe": lambda self, a, sr, span=None: "hi"})())
    monkeypatch.setattr(service, "RedisPublisher", lambda: InMemoryPublisher())
    monkeypatch.setattr(service.config, "POSTPASS_URL", "")
    calls = {"upload": 0, "notify": []}

    async def _fake_upload(audio, sr, uid):
        calls["upload"] += 1

    async def _fake_notify(uid, workspace, store_audio=True):
        calls["notify"].append(store_audio)

    monkeypatch.setattr(service, "_upload_recording", _fake_upload)
    monkeypatch.setattr(service, "_notify_meeting_completed", _fake_notify)
    frame = np.zeros(int(0.5 * SR), dtype=np.float32).astype("<i2").tobytes()
    with client.websocket_connect(f"/v1/inperson/stream?{query}&token={TOKEN}") as ws:
        for _ in range(4):
            ws.send_bytes(frame)
        ws.send_bytes(b"")
        while ws.receive_json().get("type") != "done":
            pass
    return calls


def test_inperson_store_audio_false_skips_upload_but_notifies(client, monkeypatch):
    calls = _run_inperson_ws(client, monkeypatch, "uid=m1&workspace=ws1&store_audio=false")
    assert calls["upload"] == 0          # audio NEVER transmitted when storage is off
    assert calls["notify"] == [False]    # finalize still fires, carrying the decision


def test_inperson_store_audio_default_uploads(client, monkeypatch):
    calls = _run_inperson_ws(client, monkeypatch, "uid=m1&workspace=ws1")
    assert calls["upload"] == 1          # default ON → audio stored
    assert calls["notify"] == [True]


def test_inperson_cancel_skips_finalize(client, monkeypatch):
    """A client CANCEL (WS close 4001) must NOT upload, notify, or post-pass —
    a canceled recording never enters the transcription pipeline."""
    from diarization.publisher import InMemoryPublisher

    monkeypatch.setattr(service, "NearWhisperTranscriber", lambda: type(
        "A", (), {"transcribe": lambda self, a, sr, span=None: "hi"})())
    monkeypatch.setattr(service, "RedisPublisher", lambda: InMemoryPublisher())
    monkeypatch.setattr(service.config, "POSTPASS_URL", "")
    calls = {"upload": 0, "notify": 0, "postpass": 0}

    async def _fake_upload(audio, sr, uid):
        calls["upload"] += 1

    async def _fake_notify(uid, workspace, store_audio=True):
        calls["notify"] += 1

    monkeypatch.setattr(service, "_upload_recording", _fake_upload)
    monkeypatch.setattr(service, "_notify_meeting_completed", _fake_notify)
    monkeypatch.setattr(service, "trigger_postpass",
                        lambda *a, **k: calls.__setitem__("postpass", calls["postpass"] + 1))

    frame = np.zeros(int(0.5 * SR), dtype=np.float32).astype("<i2").tobytes()
    with client.websocket_connect(f"/v1/inperson/stream?uid=m1&workspace=ws1&token={TOKEN}") as ws:
        ws.send_bytes(frame)
        ws.close(code=service.CANCEL_CLOSE_CODE)  # deliberate abort, NOT the empty end-frame

    assert calls["upload"] == 0
    assert calls["notify"] == 0
    assert calls["postpass"] == 0


def test_inperson_ws_rejects_bad_token(client):
    with pytest.raises(Exception):
        with client.websocket_connect("/v1/inperson/stream?uid=m1&token=wrong") as ws:
            ws.receive_json()


def test_ws_stream_emits_segments_then_transcript(client):
    frame = (np.zeros(int(0.5 * SR), dtype=np.float32) * 32767).astype("<i2").tobytes()
    with client.websocket_connect(f"/v1/diarize/stream?workspace=ws1&token={TOKEN}") as ws:
        # feed 3 s as 0.5 s int16 frames; MockDiarizer finalizes segments as elapsed crosses each end
        for _ in range(6):
            ws.send_bytes(frame)
        ws.send_bytes(b"")  # meeting-end sentinel
        msgs = []
        while True:
            m = ws.receive_json()
            msgs.append(m)
            if m.get("type") == "transcript":
                break
    segs = [m for m in msgs if m.get("type") != "transcript"]
    transcript = msgs[-1]
    assert segs, "expected at least one live segment"
    for s in segs:
        assert set(s) == {"start", "end", "local_speaker"}
        assert not (_IDENTITY_FIELDS & set(s))
    assert transcript["type"] == "transcript"
    assert [s["local_speaker"] for s in transcript["segments"]] == ["speaker0", "speaker1", "speaker0"]


# ── reconnect / resume (feat/ws-reconnect) ──────────────────────────────────────────────────────────
# A mid-stream DROP (socket closed WITHOUT the empty end-frame, non-4001) does NOT finalize: the session
# is held in _SESSIONS keyed by uid. Reconnect (same uid) resumes it; grace-expiry finalizes it.

def _wait_until(pred, timeout=3.0, step=0.02):
    import time as _t
    end = _t.time() + timeout
    while _t.time() < end:
        if pred():
            return True
        _t.sleep(step)
    return pred()


@pytest.fixture(autouse=True)
def _clear_inperson_sessions():
    """Keep the module-level session registry from leaking across tests."""
    yield
    service._SESSIONS.clear()


@pytest.fixture(autouse=True)
def _route_transcriber_to_near(monkeypatch):
    """The in-person path now builds its transcriber via `build_transcriber(diarizer)`. Route that to
    the (per-test patchable) `service.NearWhisperTranscriber` so the existing NEAR-fake monkeypatches
    keep injecting through it — the deepgram transcriber is unit-tested separately."""
    monkeypatch.setattr(service, "build_transcriber", lambda diarizer=None: service.NearWhisperTranscriber())


def _inperson_fakes(monkeypatch):
    from diarization.publisher import InMemoryPublisher
    monkeypatch.setattr(service, "NearWhisperTranscriber", lambda: type(
        "A", (), {"transcribe": lambda self, a, sr, span=None: "hi"})())
    monkeypatch.setattr(service, "RedisPublisher", lambda: InMemoryPublisher())
    calls = {"upload": 0, "notify": 0, "postpass": 0, "rec_len": 0}

    async def _fake_upload(audio, sr, uid):
        calls["upload"] += 1
        calls["rec_len"] = int(np.asarray(audio).shape[0])

    async def _fake_notify(uid, workspace, store_audio=True):
        calls["notify"] += 1

    monkeypatch.setattr(service, "_upload_recording", _fake_upload)
    monkeypatch.setattr(service, "_notify_meeting_completed", _fake_notify)
    monkeypatch.setattr(service, "trigger_postpass",
                        lambda *a, **k: calls.__setitem__("postpass", calls["postpass"] + 1))
    return calls


def _held(uid):
    live = service._SESSIONS.get(uid)
    return live is not None and live.detached_at is not None and not live.finalizing


def test_inperson_drop_holds_session_and_does_not_finalize(client, monkeypatch):
    monkeypatch.setattr(service, "_RESUME_GRACE_SEC", 30.0)   # long → grace won't fire during the test
    calls = _inperson_fakes(monkeypatch)
    frame = np.zeros(int(0.5 * SR), dtype=np.float32).astype("<i2").tobytes()
    with client.websocket_connect(f"/v1/inperson/stream?uid=mHold&workspace=ws1&token={TOKEN}") as ws:
        for _ in range(3):
            ws.send_bytes(frame)
        # exit WITHOUT the empty end-frame → this is a DROP, not a Stop
    assert _wait_until(lambda: _held("mHold")), "a drop must HOLD the session (grace armed), not finalize"
    assert calls["upload"] == 0 and calls["notify"] == 0 and calls["postpass"] == 0


def test_inperson_reconnect_resumes_same_recording(client, monkeypatch):
    monkeypatch.setattr(service, "_RESUME_GRACE_SEC", 30.0)
    calls = _inperson_fakes(monkeypatch)
    frame = np.zeros(int(0.5 * SR), dtype=np.float32).astype("<i2").tobytes()
    # connection 1 → 4 frames (2s), then DROP
    with client.websocket_connect(f"/v1/inperson/stream?uid=mR&workspace=ws1&token={TOKEN}") as ws:
        for _ in range(4):
            ws.send_bytes(frame)
    assert _wait_until(lambda: _held("mR")), "session must be held after the drop"
    # connection 2 (RESUME) → 4 more frames (2s), then STOP
    with client.websocket_connect(f"/v1/inperson/stream?uid=mR&workspace=ws1&token={TOKEN}") as ws:
        for _ in range(4):
            ws.send_bytes(frame)
        ws.send_bytes(b"")
        while ws.receive_json().get("type") != "done":
            pass
    assert calls["upload"] == 1 and calls["notify"] == 1, "exactly ONE finalize, on the Stop"
    # 8 frames × 0.5s = 4s; resume kept connection 1's audio (else only conn-2's 2s would remain)
    assert calls["rec_len"] >= int(7 * 0.5 * SR), "resumed recording must span BOTH connections"
    assert "mR" not in service._SESSIONS, "finalized session must be evicted"


def _make_detached(uid, dropped_ago_sec, monkeypatch):
    """Put a held-and-detached in-person session into _SESSIONS, dropped `dropped_ago_sec` ago."""
    import time as _t
    from diarization.mock import MockDiarizer
    from diarization.base import Segment
    from diarization.publisher import InMemoryPublisher
    sess = service.InPersonSession(diarizer=MockDiarizer([Segment(0.0, 1.0, "s0")]),
                                   asr=type("A", (), {"transcribe": lambda s, a, sr, span=None: "hi"})(),
                                   publisher=InMemoryPublisher(), uid=uid, workspace="ws1", sample_rate=SR)
    sess.start()
    sess.feed_audio(np.zeros(SR, dtype=np.float32))    # 1s buffered so the recording is non-empty
    live = service._LiveInPerson(session=sess, workspace="ws1", store=True, sr=SR)
    live.detached_at = _t.monotonic() - dropped_ago_sec
    service._SESSIONS[uid] = live
    return live


def test_reaper_finalizes_expired_detached_session(monkeypatch):
    """The reaper pass uploads + notifies + post-passes a held session whose reconnect grace expired,
    then evicts it. (Runs _reap_expired directly — the TestClient kills the background reaper task.)"""
    import asyncio as _aio
    monkeypatch.setattr(service, "_RESUME_GRACE_SEC", 30.0)
    calls = _inperson_fakes(monkeypatch)
    _make_detached("mReap", dropped_ago_sec=31.0, monkeypatch=monkeypatch)   # past grace → due
    _aio.run(service._reap_expired())
    assert calls["upload"] == 1 and calls["notify"] == 1 and calls["postpass"] == 1
    assert "mReap" not in service._SESSIONS, "reaped session must be evicted"


def test_reaper_leaves_within_grace_session_for_reconnect(monkeypatch):
    """A session dropped WITHIN its grace window is left held so a reconnect can still resume it."""
    import asyncio as _aio
    monkeypatch.setattr(service, "_RESUME_GRACE_SEC", 60.0)
    calls = _inperson_fakes(monkeypatch)
    _make_detached("mFresh", dropped_ago_sec=1.0, monkeypatch=monkeypatch)   # within grace → not due
    _aio.run(service._reap_expired())
    assert calls["upload"] == 0 and calls["notify"] == 0, "a session within grace must NOT be finalized"
    assert "mFresh" in service._SESSIONS
