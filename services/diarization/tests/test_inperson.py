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

    def transcribe(self, audio, sample_rate, span=None):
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


# ── decoupled API (the live WS path): feed_audio (reader) never ASRs; transcribe_and_publish (consumer) does ──

def test_feed_audio_buffers_and_diarizes_but_does_NOT_asr():
    """The core invariant of the fix: the reader's per-frame call must NOT touch ASR or publish —
    otherwise it would block on NEAR Whisper and stall the socket (the prod ~60-70s drop)."""
    d = MockDiarizer([Segment(0.0, 1.0, "speaker0"), Segment(1.0, 2.0, "speaker1")])
    asr, pub = _FakeASR(), InMemoryPublisher()
    s = _session(d, asr, pub)
    s.start()
    spans = s.feed_audio(_ramp(2.0, 0.2))
    assert [sp.local_speaker for sp in spans] == ["speaker0", "speaker1"]  # spans returned…
    assert asr.calls == []          # …but ASR was NOT invoked (no blocking in the reader)
    assert pub.published == []       # …and nothing published yet
    assert s.recording().shape[0] == 2 * SR   # audio IS buffered losslessly


def test_transcribe_and_publish_runs_asr_and_publishes():
    d = MockDiarizer([Segment(0.0, 1.0, "speaker0")])
    asr, pub = _FakeASR({0: "hello world"}), InMemoryPublisher()
    s = _session(d, asr, pub)
    s.start()
    (span,) = s.feed_audio(_ramp(1.0, 0.3))
    seg = s.transcribe_and_publish(span)
    assert seg is not None and seg["text"] == "hello world" and seg["speaker"] == "speaker0"
    assert len(asr.calls) == 1                       # ASR ran on the consumer side
    assert pub.published == [{"type": "transcription", "uid": "m1", "segments": [seg]}]


def test_decoupled_path_matches_coupled_output_and_slices():
    """feed_audio + transcribe_and_publish per span == the old coupled feed(), incl. per-span audio slices."""
    d = MockDiarizer([Segment(0.0, 1.0, "s0"), Segment(1.0, 2.0, "s1")])
    asr, pub = _FakeASR(), InMemoryPublisher()
    s = _session(d, asr, pub)
    s.start()
    audio = np.concatenate([_ramp(1.0, 0.1), _ramp(1.0, 0.9)])   # span0 = 0.1s, span1 = 0.9s
    segs = [s.transcribe_and_publish(sp) for sp in s.feed_audio(audio)]
    assert [seg["speaker"] for seg in segs] == ["s0", "s1"]
    # each span was handed its OWN slice of the growing buffer. The recording is now staged as int16 PCM
    # on disk, so allow up to one int16 quantum (1/32768) of round-trip error (lossless for real int16 audio).
    assert np.allclose(asr.calls[0], 0.1, atol=1 / 32768) and np.allclose(asr.calls[1], 0.9, atol=1 / 32768)


def test_finish_diarize_returns_trailing_spans_without_asr():
    d = MockDiarizer([Segment(0.0, 1.0, "s0")])
    asr, pub = _FakeASR(), InMemoryPublisher()
    s = _session(d, asr, pub)
    s.start()
    s.feed_audio(_ramp(1.0, 0.3))
    trailing = s.finish_diarize()
    assert asr.calls == [] and pub.published == []    # finish_diarize is ASR-free too
    assert s.finish_diarize() == []                    # idempotent after end


def test_short_span_via_consumer_returns_none_and_skips_publish():
    d = MockDiarizer([Segment(0.0, 0.2, "s0")])       # 0.2s < _MIN_ASR_SEC
    asr, pub = _FakeASR(), InMemoryPublisher()
    s = _session(d, asr, pub)
    s.start()
    (span,) = s.feed_audio(_ramp(1.0, 0.3))
    assert s.transcribe_and_publish(span) is None
    assert pub.published == []


def test_feed_audio_before_start_raises():
    import pytest
    s = _session(MockDiarizer([]), _FakeASR(), InMemoryPublisher())
    with pytest.raises(RuntimeError):
        s.feed_audio(_ramp(1.0, 0.1))


# ── #29b: diarize decoupled from buffering (reader buffers, consumer diarizes) ──

def test_append_recording_buffers_without_diarizing():
    """The reader path buffers the recording but does NOT diarize/ASR — that's the consumer's job."""
    d = MockDiarizer([Segment(0.0, 1.0, "s0")])
    asr, pub = _FakeASR(), InMemoryPublisher()
    s = _session(d, asr, pub)
    s.start()
    s.append_recording(_ramp(1.0, 0.3))
    assert s.recording().shape[0] == SR        # recording grew…
    assert asr.calls == [] and pub.published == []   # …but no diarize/ASR/publish happened here


def test_diarize_only_diarizes_without_buffering():
    """The consumer path diarizes but does NOT re-buffer the recording (the reader already did) —
    so a slow/cancelled diarize consumer can never lose recording audio."""
    d = MockDiarizer([Segment(0.0, 1.0, "s0"), Segment(1.0, 2.0, "s1")])
    asr, pub = _FakeASR(), InMemoryPublisher()
    s = _session(d, asr, pub)
    s.start()
    s.append_recording(_ramp(2.0, 0.3))        # reader buffered 2s
    before = s.recording().shape[0]
    spans = s.diarize_only(_ramp(2.0, 0.3))    # consumer diarizes the same 2s
    assert [sp.local_speaker for sp in spans] == ["s0", "s1"]   # diarizer produced spans
    assert asr.calls == [] and pub.published == []              # still no ASR here (that's transcribe_and_publish)
    assert s.recording().shape[0] == before    # diarize_only did NOT grow the recording
