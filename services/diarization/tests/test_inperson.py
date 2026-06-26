"""In-person orchestrator (P2 + P3): diarize → per-span ASR → publish, identity-free.

Drives InPersonSession with a MockDiarizer + a fake transcriber + InMemoryPublisher, asserting the
published segments are speaker-attributed by `local_speaker` (NOT identity), that the per-span ASR gets
the right slice of audio, and that short/empty spans are skipped.
"""
import numpy as np

from diarization.base import Segment
from diarization.inperson import InPersonSession
from diarization.mock import MockDiarizer
from diarization.publisher import InMemoryPublisher

SR = 16_000
_IDENTITY_FIELDS = {"voiceprint_id", "name", "decision", "confidence"}


class _FakeASR:
    """Records the audio it was handed; returns a per-call canned text keyed by call order."""

    def __init__(self, texts=None):
        self.calls = []
        self._texts = texts or {}

    def transcribe(self, audio, sample_rate):
        self.calls.append(np.asarray(audio).copy())
        return self._texts.get(len(self.calls) - 1, f"text{len(self.calls)}")


def _ramp(seconds: float, value: float) -> np.ndarray:
    return np.full(int(seconds * SR), value, dtype=np.float32)


def _session(diarizer, asr, pub):
    return InPersonSession(diarizer=diarizer, asr=asr, publisher=pub, uid="m1", workspace="ws1",
                           sample_rate=SR)


def test_publishes_speaker_attributed_segments_no_identity():
    d = MockDiarizer([Segment(0.0, 1.0, "speaker0"), Segment(1.0, 2.0, "speaker1"),
                      Segment(2.0, 3.0, "speaker0")])
    asr, pub = _FakeASR(), InMemoryPublisher()
    s = _session(d, asr, pub)
    s.start()
    out = s.feed(_ramp(3.0, 0.2))    # whole clip in one frame → mock finalizes all three spans
    out += s.finish()
    # three published transcription batches, each one segment, attributed by local_speaker
    assert [b["uid"] for b in pub.published] == ["m1", "m1", "m1"]
    speakers = [b["segments"][0]["speaker"] for b in pub.published]
    assert speakers == ["speaker0", "speaker1", "speaker0"]
    for b in pub.published:
        seg = b["segments"][0]
        assert set(seg) >= {"start", "end", "text", "speaker", "completed"}
        assert not (_IDENTITY_FIELDS & set(seg))   # capture never emits identity
        assert seg["completed"] is True


def test_each_span_gets_its_own_audio_slice():
    d = MockDiarizer([Segment(0.0, 1.0, "s0"), Segment(1.0, 2.0, "s1")])
    asr, pub = _FakeASR(), InMemoryPublisher()
    s = _session(d, asr, pub)
    s.start()
    # distinct amplitudes per second so we can verify the slice handed to ASR
    audio = np.concatenate([_ramp(1.0, 0.1), _ramp(1.0, 0.9)])
    s.feed(audio); s.finish()
    assert len(asr.calls) == 2
    assert abs(float(asr.calls[0].mean()) - 0.1) < 1e-3   # span 0 → first second
    assert abs(float(asr.calls[1].mean()) - 0.9) < 1e-3   # span 1 → second second


def test_short_span_is_skipped():
    d = MockDiarizer([Segment(0.0, 0.2, "s0")])   # 0.2s < _MIN_ASR_SEC
    asr, pub = _FakeASR(), InMemoryPublisher()
    s = _session(d, asr, pub)
    s.start(); s.feed(_ramp(1.0, 0.3)); s.finish()
    assert asr.calls == [] and pub.published == []


def test_empty_asr_text_not_published():
    d = MockDiarizer([Segment(0.0, 1.0, "s0")])
    asr, pub = _FakeASR(texts={0: "   "}), InMemoryPublisher()
    s = _session(d, asr, pub)
    s.start(); s.feed(_ramp(1.0, 0.3)); s.finish()
    assert pub.published == []


def test_recording_is_buffered_for_handoff():
    d = MockDiarizer([])
    s = _session(d, _FakeASR(), InMemoryPublisher())
    s.start()
    s.feed(_ramp(1.0, 0.5)); s.feed(_ramp(1.0, 0.5))
    rec = s.recording()
    assert rec.shape[0] == 2 * SR


def test_feed_before_start_raises():
    s = _session(MockDiarizer([]), _FakeASR(), InMemoryPublisher())
    import pytest
    with pytest.raises(RuntimeError):
        s.feed(_ramp(1.0, 0.1))


def test_absolute_stamps_when_clock_given():
    d = MockDiarizer([Segment(0.0, 1.0, "s0")])
    s = InPersonSession(diarizer=d, asr=_FakeASR(), publisher=InMemoryPublisher(),
                        uid="m1", workspace="ws1", sample_rate=SR, clock=lambda t: f"T{t:.1f}")
    s.start(); out = s.feed(_ramp(1.0, 0.3)); out += s.finish()
    seg = out[0]
    assert seg["absolute_start_time"] == "T0.0" and seg["absolute_end_time"] == "T1.0"
