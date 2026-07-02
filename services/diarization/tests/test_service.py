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
    monkeypatch.setattr(service, "build_diarizer", lambda: MockDiarizer(_script()))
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
        def transcribe(self, audio, sample_rate):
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


def _run_inperson_ws(client, monkeypatch, query: str):
    """Drive a full in-person WS session, recording upload/notify calls (Task #30)."""
    from diarization.publisher import InMemoryPublisher

    monkeypatch.setattr(service, "NearWhisperTranscriber", lambda: type(
        "A", (), {"transcribe": lambda self, a, sr: "hi"})())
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
        "A", (), {"transcribe": lambda self, a, sr: "hi"})())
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
