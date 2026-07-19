"""Deepgram batch engine (M1) + the Segment.text seam. Torch-free; httpx is mocked."""
import numpy as np
import pytest

from diarization import config, factory
from diarization.base import Segment
from diarization.diarize_only import segment_dict
from diarization.factory import DiarizerUnavailable
from diarization import deepgram_engine
from diarization.deepgram_engine import DeepgramBatchDiarizer, utterances_to_segments


# ── Segment.text seam ───────────────────────────────────────────

def test_segment_text_defaults_none_and_dict_omits_it():
    s = Segment(0.0, 1.0, "g0")
    assert s.text is None
    assert segment_dict(s) == {"start": 0.0, "end": 1.0, "local_speaker": "g0"}  # no `text` key


def test_segment_dict_includes_text_when_present():
    s = Segment(0.0, 1.0, "g0", text="hello")
    assert segment_dict(s) == {"start": 0.0, "end": 1.0, "local_speaker": "g0", "text": "hello"}


# ── utterance → segment mapping ─────────────────────────────────

def test_utterances_map_to_gN_labels_with_text_sorted():
    utts = [
        {"start": 1.3, "end": 2.0, "speaker": 1, "transcript": "hi"},
        {"start": 0.0, "end": 1.2, "speaker": 0, "transcript": "hello there"},
    ]
    segs = utterances_to_segments(utts)
    assert segs == [
        Segment(0.0, 1.2, "g0", text="hello there"),
        Segment(1.3, 2.0, "g1", text="hi"),
    ]


def test_utterances_missing_speaker_defaults_g0_and_strips_text():
    segs = utterances_to_segments([{"start": 0.0, "end": 1.0, "transcript": "  hey  "}])
    assert segs == [Segment(0.0, 1.0, "g0", text="hey")]


# ── DeepgramBatchDiarizer.finish() (httpx mocked) ───────────────

class _FakeResp:
    def __init__(self, payload):
        self._p = payload
    def raise_for_status(self):
        pass
    def json(self):
        return self._p


class _FakeClient:
    """Captures the request and returns a canned payload."""
    calls: list = []
    payload: dict = {}

    def __init__(self, **kw):
        pass
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False
    def post(self, url, params=None, headers=None, content=None):
        _FakeClient.calls.append({"url": url, "params": params, "headers": headers, "content": content})
        return _FakeResp(_FakeClient.payload)


def _mock_httpx(monkeypatch, payload):
    _FakeClient.calls = []
    _FakeClient.payload = payload
    monkeypatch.setattr(deepgram_engine.httpx, "Client", _FakeClient)


def test_batch_finish_returns_text_segments_and_sends_correct_request(monkeypatch):
    _mock_httpx(monkeypatch, {"results": {"utterances": [
        {"start": 0.0, "end": 1.2, "speaker": 0, "transcript": "hello there"},
        {"start": 1.3, "end": 2.0, "speaker": 1, "transcript": "hi"},
    ]}})
    eng = DeepgramBatchDiarizer(api_key="test-key", host="api.deepgram.com", model="nova-3")
    eng.start("ws1")
    assert eng.feed(np.zeros(8000, np.float32), 16_000) == []   # batch: no incremental output
    segs = eng.finish()
    assert segs == [Segment(0.0, 1.2, "g0", text="hello there"), Segment(1.3, 2.0, "g1", text="hi")]

    req = _FakeClient.calls[-1]
    assert req["url"] == "https://api.deepgram.com/v1/listen"
    assert req["params"]["diarize"] == "true" and req["params"]["utterances"] == "true"
    assert req["params"]["mip_opt_out"] == "true"          # locked: no third-party retention
    assert req["headers"]["Authorization"] == "Token test-key"
    assert req["headers"]["Content-Type"] == "audio/wav"
    assert req["content"][:4] == b"RIFF"                    # a real WAV was sent


def test_batch_empty_buffer_returns_empty(monkeypatch):
    _mock_httpx(monkeypatch, {"results": {"utterances": []}})
    eng = DeepgramBatchDiarizer(api_key="test-key")
    eng.start("ws1")
    assert eng.finish() == []


def test_batch_no_speech_returns_empty(monkeypatch):
    _mock_httpx(monkeypatch, {"results": {"utterances": []}})
    eng = DeepgramBatchDiarizer(api_key="test-key")
    eng.start("ws1")
    eng.feed(np.zeros(1600, np.float32), 16_000)
    assert eng.finish() == []


def test_batch_missing_key_raises(monkeypatch):
    eng = DeepgramBatchDiarizer(api_key="")
    eng.start("ws1")
    eng.feed(np.zeros(1600, np.float32), 16_000)
    with pytest.raises(RuntimeError, match="CAPTURE_DEEPGRAM_API_KEY"):
        eng.finish()


def test_batch_wrong_sample_rate_raises():
    eng = DeepgramBatchDiarizer(api_key="test-key")
    eng.start("ws1")
    with pytest.raises(ValueError):
        eng.feed(np.zeros(1600, np.float32), 8_000)


# ── factory wiring ──────────────────────────────────────────────

def test_factory_deepgram_batch(monkeypatch):
    monkeypatch.setattr(config, "DIARIZATION_ENGINE", "deepgram")
    monkeypatch.setattr(config, "DEEPGRAM_API_KEY", "test-key")
    assert isinstance(factory.build_diarizer(mode="batch"), DeepgramBatchDiarizer)


def test_factory_deepgram_without_key_unavailable(monkeypatch):
    monkeypatch.setattr(config, "DIARIZATION_ENGINE", "deepgram")
    monkeypatch.setattr(config, "DEEPGRAM_API_KEY", "")
    with pytest.raises(DiarizerUnavailable):
        factory.build_diarizer(mode="batch")
