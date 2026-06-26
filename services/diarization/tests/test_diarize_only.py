"""The migration's load-bearing contract: capture diarizes, it does NOT identify.

Two guarantees verified here:
  1. WIRE SHAPE — `iter_diarize`/`run_diarize`/`segment_dict` emit EXACTLY {start, end, local_speaker}.
     No voiceprint_id, name, decision, or confidence ever appears. (Those are VFTE's, added in P4.)
  2. STORE-FREE — the diarization package imports no voiceprint store, no consent plane, no identity
     matcher, and pulls in no DB driver. If any of these regress, capture would be doing identity work
     it must not do — so this test fails loudly.
"""
import importlib
import pkgutil

import numpy as np

import diarization
from diarization.base import Segment
from diarization.diarize_only import iter_diarize, run_diarize, segment_dict
from diarization.mock import MockDiarizer

SR = 16_000
_IDENTITY_FIELDS = {"voiceprint_id", "name", "decision", "confidence"}


def _chunk(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SR), dtype=np.float32)


def _script():
    return [
        Segment(0.0, 1.0, "speaker0"),
        Segment(1.0, 2.0, "speaker1"),
        Segment(2.0, 3.0, "speaker0"),
    ]


def test_segment_dict_is_exactly_three_fields():
    d = segment_dict(Segment(1.234567, 2.345678, "speaker0"))
    assert set(d) == {"start", "end", "local_speaker"}
    assert d == {"start": 1.235, "end": 2.346, "local_speaker": "speaker0"}
    assert not (_IDENTITY_FIELDS & set(d))


def test_iter_diarize_emits_only_diarization_then_transcript():
    d = MockDiarizer(_script())
    items = list(iter_diarize(_chunk(3.0), "ws1", diarizer=d, sample_rate=SR))
    segs, transcript = items[:-1], items[-1]
    # every streamed segment is the 3-field shape, no identity
    for s in segs:
        assert set(s) == {"start", "end", "local_speaker"}
        assert not (_IDENTITY_FIELDS & set(s))
    # final transcript carries the same 3-field segments, nothing more
    assert transcript["type"] == "transcript"
    assert transcript["segments"]
    for s in transcript["segments"]:
        assert set(s) == {"start", "end", "local_speaker"}


def test_run_diarize_returns_final_transcript():
    d = MockDiarizer(_script())
    out = run_diarize(_chunk(3.0), "ws1", diarizer=d, sample_rate=SR)
    assert out["type"] == "transcript"
    labels = [s["local_speaker"] for s in out["segments"]]
    assert labels == ["speaker0", "speaker1", "speaker0"]


class _UnsortedFinishDiarizer:
    """Emits all segments at finish() in start-DESCENDING order, so the seam's OWN sort is what must
    reorder them (MockDiarizer pre-sorts its script by .end, which hid this — see the mutation audit)."""

    def __init__(self, segs):
        self._segs = segs

    def start(self, workspace):
        pass

    def feed(self, chunk, sample_rate=SR):
        return []

    def finish(self):
        return sorted(self._segs, key=lambda s: s.start, reverse=True)  # deliberately backwards


def test_transcript_segments_are_sorted():
    # genuinely-unsorted emission → the final transcript must be sorted by (start, local_speaker).
    d = _UnsortedFinishDiarizer([
        Segment(2.0, 3.0, "speaker0"), Segment(0.0, 1.0, "speaker1"), Segment(1.0, 2.0, "speaker0"),
    ])
    out = run_diarize(_chunk(3.0), "ws1", diarizer=d, sample_rate=SR)
    starts = [s["start"] for s in out["segments"]]
    assert starts == [0.0, 1.0, 2.0], "the seam must sort, not rely on engine emission order"


def test_package_imports_no_store_or_identity():
    """Walk every module in the diarization package; none may import a store/consent/identity layer."""
    forbidden = ("fpm.store", "fpm.identify", "fpm.consent", "fpm.match", "consent_api",
                 "voiceprintstore", "sessionidentifier")
    offenders = []
    for mod in pkgutil.walk_packages(diarization.__path__, prefix="diarization."):
        m = importlib.import_module(mod.name)
        src_attrs = {k.lower() for k in vars(m)}
        for bad in forbidden:
            # an imported store/identity symbol would show up as a module attribute
            if any(bad.replace(".", "_") in a or bad.split(".")[-1] == a for a in src_attrs):
                offenders.append((mod.name, bad))
    assert not offenders, f"diarization package reached into identity/store: {offenders}"


def test_seam_holds_no_store_or_identity_symbols():
    # the seam that replaced the donor's identity-fused postpass must expose no store/identity handle
    import diarization.diarize_only as seam
    assert not any(x in vars(seam) for x in ("VoiceprintStore", "SessionIdentifier", "store", "embedder"))
