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


def test_utterances_skip_bad_timing_keep_good():
    # Missing/unusable TIMING must not nuke the whole post-pass — skip that one, keep the good ones.
    segs = utterances_to_segments([
        {"start": 1.0, "speaker": 0, "transcript": "no end"},               # missing end → skipped
        {"start": "x", "end": 3.0, "speaker": 0, "transcript": "bad start"}, # non-numeric → skipped
        {"start": 2.0, "end": 3.0, "speaker": 1, "transcript": "good"},      # kept
    ])
    assert segs == [Segment(2.0, 3.0, "g1", text="good")]


def test_utterances_null_speaker_keeps_text_as_g0():
    # A null/missing speaker is NOT fatal — keep the transcript under g0 rather than dropping text.
    segs = utterances_to_segments([{"start": 0.0, "end": 1.0, "speaker": None, "transcript": "hi"}])
    assert segs == [Segment(0.0, 1.0, "g0", text="hi")]


def test_spanbuilder_skips_word_with_bad_timing():
    from diarization.deepgram_engine import SpanBuilder
    b = SpanBuilder(gap_sec=0.6, max_span_sec=10.0)
    b.add_final([{"start": 0.0, "speaker": 0, "punctuated_word": "x"},              # missing end → skipped
                 {"start": 0.6, "end": 1.0, "speaker": 0, "punctuated_word": "ok"}]) # kept
    assert b.text_for(0.0, 1.0) == "ok"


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


# ════════════════════════════════════════════════════════════════════════════════════════════
# M2 — live streaming
# ════════════════════════════════════════════════════════════════════════════════════════════
import json
import threading

from diarization.asr import NearWhisperTranscriber, build_transcriber
from diarization.deepgram_engine import (
    DeepgramLiveDiarizer, DeepgramSession, DeepgramTranscriber, SpanBuilder,
)


def _w(start, end, spk, word):
    return {"start": start, "end": end, "speaker": spk, "punctuated_word": word}


# ── SpanBuilder (deterministic, thread-free) ────────────────────

def test_spanbuilder_cuts_on_speaker_change():
    b = SpanBuilder(gap_sec=0.6, max_span_sec=10.0)
    b.add_final([_w(0.0, 0.5, 0, "Hello"), _w(0.6, 1.0, 0, "there")])
    assert b.drain(flush=False) == []                       # last group still open
    b.add_final([_w(1.5, 2.0, 1, "Hi"), _w(2.1, 2.5, 1, "back")])
    out = b.drain(flush=False)
    assert out == [Segment(0.0, 1.0, "speaker0")]           # speaker0 closed by the s1 boundary; pure (no text)
    assert out[0].text is None
    assert b.drain(flush=True) == [Segment(1.5, 2.5, "speaker1")]


def test_spanbuilder_cuts_on_gap():
    b = SpanBuilder(gap_sec=0.6, max_span_sec=10.0)
    b.add_final([_w(0.0, 0.5, 0, "one"), _w(2.0, 2.5, 0, "two")])   # 1.5s gap > 0.6 → boundary
    assert b.drain(flush=False) == [Segment(0.0, 0.5, "speaker0")]


def test_spanbuilder_cuts_on_max_span():
    b = SpanBuilder(gap_sec=0.6, max_span_sec=3.0)
    b.add_final([_w(0.0, 1.0, 0, "a"), _w(1.1, 2.0, 0, "b"), _w(2.1, 3.5, 0, "c"), _w(3.6, 4.0, 0, "d")])
    out = b.drain(flush=True)
    assert len(out) >= 2 and out[0].start == 0.0            # long same-speaker run is chopped


def test_spanbuilder_text_for_reads_words_in_range():
    b = SpanBuilder(gap_sec=0.6, max_span_sec=10.0)
    b.add_final([_w(0.0, 0.5, 0, "Hello"), _w(0.6, 1.0, 0, "there"), _w(1.5, 2.0, 1, "Hi")])
    assert b.text_for(0.0, 1.0) == "Hello there"
    assert b.text_for(1.4, 2.1) == "Hi"


# ── DeepgramSession with a fake WS ──────────────────────────────

class _FakeWS:
    """Yields scripted Deepgram messages; if keep_open, blocks after them until close() (like a real
    idle WS) so feed_audio still sees an OPEN connection. Records sent frames."""
    def __init__(self, messages, keep_open=False):
        self._messages = list(messages)
        self._keep_open = keep_open
        self._closed = threading.Event()
        self.sent = []
    def __iter__(self):
        for m in self._messages:
            yield m
        if self._keep_open:
            self._closed.wait()      # simulate an open WS blocked on recv until close()
    def send(self, data):
        self.sent.append(data)
    def close(self):
        self._closed.set()


def _results(words, is_final=True):
    return json.dumps({"type": "Results", "is_final": is_final,
                       "channel": {"alternatives": [{"words": words}]}})


def _session_with(messages, keep_open=False):
    fake = _FakeWS(messages, keep_open=keep_open)
    sess = DeepgramSession(api_key="k", connect=lambda url, key: fake)
    return sess, fake


def test_session_emits_spans_and_text(monkeypatch):
    monkeypatch.setattr(config, "DEEPGRAM_GAP_SEC", 0.6)
    monkeypatch.setattr(config, "DEEPGRAM_MAX_SPAN_SEC", 10.0)
    msgs = [
        _results([_w(0.0, 0.5, 0, "Hello"), _w(0.6, 1.0, 0, "there")]),
        _results([_w(1.5, 2.0, 1, "Hi"), _w(2.1, 2.5, 1, "back")]),
    ]
    sess, _ = _session_with(msgs)
    sess.start("ws1")
    segs = sess.finish(drain_timeout=2.0)
    assert [s.local_speaker for s in segs] == ["speaker0", "speaker1"]
    assert sess.text_for(0.0, 1.0) == "Hello there"
    assert sess.text_for(1.5, 2.5) == "Hi back"


def test_session_ignores_interim(monkeypatch):
    msgs = [_results([_w(0.0, 0.5, 0, "draft")], is_final=False)]   # interim → not committed
    sess, _ = _session_with(msgs)
    sess.start("ws1")
    assert sess.finish(drain_timeout=2.0) == []


def test_session_feed_sends_pcm(monkeypatch):
    sess, fake = _session_with([], keep_open=True)   # stays open so feed sees a live connection
    sess.start("ws1")
    sess.feed_audio(np.zeros(8000, np.float32))
    fake.close()                                     # let the receiver end before finish drains
    sess.finish(drain_timeout=2.0)
    assert any(isinstance(x, (bytes, bytearray)) for x in fake.sent)   # PCM sent
    assert any(isinstance(x, str) and "CloseStream" in x for x in fake.sent)  # closed cleanly


def test_session_missing_key_raises():
    with pytest.raises(RuntimeError, match="CAPTURE_DEEPGRAM_API_KEY"):
        DeepgramSession(api_key="").start("ws1")


# ── live diarizer + transcriber faces ───────────────────────────

def test_live_diarizer_emits_pure_segments(monkeypatch):
    sess, _ = _session_with([_results([_w(0.0, 0.5, 0, "hi"), _w(0.6, 1.0, 0, "yo")]),
                             _results([_w(2.0, 2.5, 1, "sup")])])
    diar = DeepgramLiveDiarizer(session=sess)
    diar.start("ws1")
    segs = diar.finish()
    assert all(s.text is None for s in segs)             # seam stays pure; text via transcriber
    assert [s.local_speaker for s in segs] == ["speaker0", "speaker1"]


def test_transcriber_reads_session_and_skips_audio():
    sess, _ = _session_with([])
    sess._builder.add_final([_w(0.0, 1.0, 0, "hello world")])   # seed the buffer directly
    tr = DeepgramTranscriber(sess)
    assert tr.needs_audio is False
    assert tr.transcribe(np.zeros(0, np.float32), 16_000, span=Segment(0.0, 1.0, "speaker0")) == "hello world"


def test_build_transcriber_near_default(monkeypatch):
    monkeypatch.setattr(config, "TRANSCRIBER_ENGINE", "near")
    assert isinstance(build_transcriber(None), NearWhisperTranscriber)


def test_build_transcriber_deepgram_shares_session(monkeypatch):
    monkeypatch.setattr(config, "TRANSCRIBER_ENGINE", "deepgram")
    sess, _ = _session_with([])
    diar = DeepgramLiveDiarizer(session=sess)
    tr = build_transcriber(diar)
    assert isinstance(tr, DeepgramTranscriber) and tr._session is sess   # SAME session


def test_build_transcriber_deepgram_requires_deepgram_diarizer(monkeypatch):
    monkeypatch.setattr(config, "TRANSCRIBER_ENGINE", "deepgram")
    with pytest.raises(RuntimeError, match="requires CAPTURE_DIARIZER=deepgram"):
        build_transcriber(None)


def test_factory_deepgram_live(monkeypatch):
    monkeypatch.setattr(config, "DIARIZATION_ENGINE", "deepgram")
    monkeypatch.setattr(config, "DEEPGRAM_API_KEY", "k")
    assert isinstance(factory.build_diarizer(mode="live"), DeepgramLiveDiarizer)
