"""Independent test suite for the disk-backed int16-PCM recording buffer of InPersonSession.

The recording buffer moved from an in-RAM list[np.ndarray] (float32) to an EPHEMERAL file on disk at
<recording_dir>/<uid>.pcm, stored as raw int16 PCM (little-endian, 2 bytes/sample):
    append_recording(float32_chunk) -> writes int16 PCM
    recording()                      -> reads the whole file back as float32
    _slice(start_sec, end_sec)       -> seek + reads just that span's byte range
    cleanup_recording()              -> deletes the file

These tests target fidelity/correctness of that on-disk buffer with assertions that FAIL under plausible
bugs (wrong byte offset, wrong int16 scale, format regressions, cleanup no-op). They construct the session
with fakes + recording_dir=str(tmp_path) so nothing touches the repo's default recordings/ dir.
"""
import numpy as np
import pytest

from diarization.inperson import InPersonSession
from diarization.mock import MockDiarizer
from diarization.publisher import InMemoryPublisher

# Reuse the fake ASR style from the existing suite (records the audio it was handed).
from tests.test_inperson import _FakeASR

SR = 16_000
QUANTUM = 1 / 32768   # one int16 least-significant-bit in float32 terms


def _session(tmp_path):
    """A started InPersonSession whose recording lands entirely inside tmp_path (no repo writes)."""
    s = InPersonSession(diarizer=MockDiarizer([]), asr=_FakeASR(), publisher=InMemoryPublisher(),
                        uid="rec1", workspace="ws1", sample_rate=SR, recording_dir=str(tmp_path))
    s.start()
    return s


# ── 1. int16 round-trip fidelity ────────────────────────────────────────────

def test_int16_derived_audio_roundtrips_exactly(tmp_path):
    """Frames that are already int16-derived must round-trip LOSSLESSLY through the on-disk PCM buffer."""
    s = _session(tmp_path)
    n = 5000
    # values (k-500)/32768 for k in 0..999 repeating: each is exactly int16 k-500 / 32768 → lossless.
    frame = ((np.arange(n) % 1000) - 500).astype(np.float32) / 32768.0
    s.append_recording(frame)
    out = s.recording()
    assert out.shape[0] == n
    assert np.array_equal(out, frame)   # EXACT — not merely close


def test_arbitrary_float_roundtrips_within_int16_quantum(tmp_path):
    """An arbitrary float (0.1) is not int16-exact; it must round-trip within one int16 quantum,
    but need NOT be bit-exact (this is a lossy int16 stage, by design)."""
    s = _session(tmp_path)
    frame = np.full(4000, 0.1, dtype=np.float32)
    s.append_recording(frame)
    out = s.recording()
    assert out.shape[0] == frame.shape[0]
    assert np.max(np.abs(out - frame)) <= QUANTUM
    # 0.1 * 32768 = 3276.8 → rounds to 3277 → 3277/32768 != 0.1, so it is genuinely quantized (lossy).
    assert not np.array_equal(out, frame)


# ── 2. _slice byte-range correctness (the load-bearing one) ──────────────────

def test_slice_matches_recording_subrange_for_several_ranges(tmp_path):
    """_slice(a,b) must equal recording()[a*sr : b*sr] within the int16 quantum, for a start-at-0 span,
    an interior span, and an end-clamped span (end beyond _n). A wrong byte offset (forgetting the int16
    x2, or a half-offset) returns shifted/garbage audio and this comparison goes RED."""
    s = _session(tmp_path)
    total_sec = 4
    n = total_sec * SR   # 64000 samples, fits int16 range strictly-monotonically → no aliasing
    # A strictly-increasing, int16-exact per-sample ramp so ANY shift/offset error is visible (a periodic
    # ramp could alias at second boundaries; this one gives every sample a unique value).
    ramp = (np.arange(n) - 32000).astype(np.float32) / 32768.0
    s.append_recording(ramp)
    full = s.recording()
    assert full.shape[0] == n

    ranges = [
        (0.0, 1.0),          # start at 0
        (1.0, 2.5),          # interior span
        (2.0, 3.0),          # interior span
        (3.0, 10.0),         # end clamped beyond _n (only 4s exist)
    ]
    for a_sec, b_sec in ranges:
        got = s._slice(a_sec, b_sec)
        expected = full[int(a_sec * SR): int(b_sec * SR)]
        assert got.shape == expected.shape, f"shape mismatch for {(a_sec, b_sec)}: {got.shape} vs {expected.shape}"
        assert np.max(np.abs(got - expected)) <= QUANTUM, f"content mismatch for {(a_sec, b_sec)}"
        # And since the ramp is int16-exact, the slice must be EXACT — catches sub-quantum shifts too.
        assert np.array_equal(got, expected), f"non-exact slice for {(a_sec, b_sec)}"


def test_slice_interior_is_not_prefix(tmp_path):
    """Guard against an offset bug that returns bytes from the file start regardless of a_sec: an interior
    slice must differ from the same-length prefix slice."""
    s = _session(tmp_path)
    n = 4 * SR
    ramp = (np.arange(n) - 32000).astype(np.float32) / 32768.0   # strictly monotonic, int16-exact
    s.append_recording(ramp)
    interior = s._slice(2.0, 3.0)
    prefix = s._slice(0.0, 1.0)
    assert interior.shape == prefix.shape
    assert not np.array_equal(interior, prefix)   # a from-start offset bug would make these equal


# ── 3. on-disk format is int16 ───────────────────────────────────────────────

def test_on_disk_file_is_int16_pcm(tmp_path):
    """The persisted file must be exactly n_samples*2 bytes and reinterpret as <i2 matching the input."""
    s = _session(tmp_path)
    n = 1234
    frame = ((np.arange(n) % 1000) - 500).astype(np.float32) / 32768.0
    s.append_recording(frame)
    s.close_recording()   # flush + close so the file is fully on disk

    path = tmp_path / "rec1.pcm"
    assert path.exists()
    raw = path.read_bytes()
    assert len(raw) == n * 2   # int16 = 2 bytes/sample

    as_i16 = np.frombuffer(raw, dtype="<i2")
    expected_i16 = np.clip(np.round(frame * 32768.0), -32768, 32767).astype("<i2")
    assert np.array_equal(as_i16, expected_i16)


# ── 4. cleanup deletes ───────────────────────────────────────────────────────

def test_cleanup_deletes_file_and_recording_is_empty(tmp_path):
    s = _session(tmp_path)
    s.append_recording(np.full(SR, 0.2, dtype=np.float32))
    path = tmp_path / "rec1.pcm"
    assert path.exists()

    s.cleanup_recording()
    assert not path.exists()                 # file removed
    out = s.recording()                      # no crash after cleanup
    assert isinstance(out, np.ndarray) and out.shape[0] == 0


# ── 5. empty recording ───────────────────────────────────────────────────────

def test_recording_empty_before_any_append(tmp_path):
    s = _session(tmp_path)
    out = s.recording()
    assert isinstance(out, np.ndarray) and out.shape[0] == 0


def test_slice_empty_before_any_append(tmp_path):
    s = _session(tmp_path)
    out = s._slice(0.0, 1.0)
    assert isinstance(out, np.ndarray) and out.shape[0] == 0
