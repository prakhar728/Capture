"""Adversarial: the in-person `_transcribe_span` needs_audio gate (Deepgram session-backed ASR).

The happy-path suite only exercises the default (needs_audio=True, NEAR) path, where the span audio
IS sliced and handed to ASR. The Deepgram transcriber sets needs_audio=False: its text comes from the
shared live session by TIME RANGE, so the orchestrator must (a) NOT slice/hand real audio, (b) still
pass the span object through, and (c) NOT skip the span merely because no audio was buffered for it.
"""
import numpy as np

from diarization.base import Segment
from diarization.inperson import InPersonSession
from diarization.mock import MockDiarizer
from diarization.publisher import InMemoryPublisher

SR = 16_000


class _SessionBackedASR:
    """Mimics DeepgramTranscriber: needs_audio=False; records what it was handed."""
    needs_audio = False

    def __init__(self, text="from session"):
        self.calls = []
        self._text = text

    def transcribe(self, audio, sample_rate, span=None):
        self.calls.append({"audio_size": int(np.asarray(audio).size), "span": span})
        return self._text


def _session(diarizer, asr):
    return InPersonSession(diarizer=diarizer, asr=asr, publisher=InMemoryPublisher(),
                           uid="m1", workspace="ws1", sample_rate=SR)


def _ramp(seconds: float, value: float) -> np.ndarray:
    return np.full(int(seconds * SR), value, dtype=np.float32)


def test_needs_audio_false_gets_no_sliced_audio_but_gets_the_span():
    d = MockDiarizer([Segment(0.0, 1.0, "speaker0")])
    asr = _SessionBackedASR("hello world")
    s = _session(d, asr)
    s.start()
    # Buffer a full second of real audio; a needs_audio=True path WOULD slice & hand it.
    (span,) = s.feed_audio(_ramp(1.0, 0.4))
    seg = s.transcribe_and_publish(span)
    assert seg is not None and seg["text"] == "hello world"
    assert seg["speaker"] == "speaker0"
    assert len(asr.calls) == 1
    # The gate: NO audio was sliced/handed (size 0), even though 1s was buffered.
    assert asr.calls[0]["audio_size"] == 0
    # …and the span object WAS passed through so the session can look up its own buffer.
    assert asr.calls[0]["span"] is span


def test_needs_audio_false_is_not_skipped_when_no_audio_buffered():
    # A needs_audio=True transcriber would return None here (empty slice → skipped). The
    # session-backed path must NOT be gated on buffered audio — its text comes from the stream.
    d = MockDiarizer([])
    asr = _SessionBackedASR("streamed text")
    s = _session(d, asr)
    s.start()
    seg = s.transcribe_and_publish(Segment(0.0, 1.0, "speaker0"))   # nothing buffered
    assert seg is not None and seg["text"] == "streamed text"
    assert asr.calls[0]["audio_size"] == 0
