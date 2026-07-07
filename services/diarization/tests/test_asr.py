"""ASR client helpers — payload parsing + WAV encoding (no network)."""
import numpy as np

from diarization.asr import _text_from_payload, _wav_bytes


def test_text_from_verbose_json_segments():
    payload = {"segments": [{"text": " Hello"}, {"text": "world "}]}
    assert _text_from_payload(payload) == "Hello world"


def test_text_from_top_level_text():
    assert _text_from_payload({"text": "  just text "}) == "just text"


def test_text_from_empty_payload():
    assert _text_from_payload({}) == ""
    assert _text_from_payload({"segments": []}) == ""


def test_wav_bytes_is_a_valid_wav():
    blob = _wav_bytes(np.zeros(16000, dtype=np.float32), 16000)
    assert blob[:4] == b"RIFF" and blob[8:12] == b"WAVE"


# ── #36: the near.ai POST forces the decode language + temperature ──

class _FakeResp:
    def raise_for_status(self): pass
    def json(self): return {"text": "hello"}


def _fake_client(captured):
    class _Client:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def post(self, url, *, headers=None, files=None, data=None):
            captured["data"] = dict(data or {})
            return _FakeResp()
    return _Client


def test_transcribe_forces_language_and_temperature(monkeypatch):
    """#36: the near.ai transcribe POST must carry language=en + temperature=0 (not just model)."""
    import httpx
    from diarization.asr import NearWhisperTranscriber
    captured = {}
    monkeypatch.setattr(httpx, "Client", _fake_client(captured))
    t = NearWhisperTranscriber(url="https://x/v1/audio/transcriptions", token="tok",
                               model="openai/whisper-large-v3", language="en")
    assert t.transcribe(np.zeros(1600, dtype=np.float32), 16000) == "hello"
    d = captured["data"]
    assert d["language"] == "en"
    assert d["temperature"] == "0"
    assert d["model"] == "openai/whisper-large-v3"
    assert d["response_format"] == "verbose_json"


def test_transcribe_omits_language_when_empty(monkeypatch):
    """language="" restores auto-detect — the field must be ABSENT, not sent empty."""
    import httpx
    from diarization.asr import NearWhisperTranscriber
    captured = {}
    monkeypatch.setattr(httpx, "Client", _fake_client(captured))
    t = NearWhisperTranscriber(url="https://x", token="tok", language="")
    t.transcribe(np.zeros(1600, dtype=np.float32), 16000)
    assert "language" not in captured["data"]
    assert captured["data"]["temperature"] == "0"   # temperature still forced
