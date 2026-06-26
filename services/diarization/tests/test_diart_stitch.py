"""diart span-stitching logic — pins MERGE_GAP_SEC (deferred quiet-close) and MAX_SPAN_SEC (long-turn
chop) directly, torch-free.

The real diart engine test (test_diart_engine.py) only asserts coarse properties (2 speakers, spans
>=1s, in-bounds), which the mutation audit showed leaves both tunable constants unguarded — setting
MERGE_GAP_SEC=100 or MAX_SPAN_SEC=0.001 changed the output materially but stayed green. These tests
drive `_ingest_and_finalize` over a hand-built `_raw` stream (the buffer diart fills per feed), so the
stitching math is pinned without diart/torch and the constants become load-bearing.
"""
import numpy as np

from diarization import diart_engine
from diarization.diart_engine import MAX_SPAN_SEC, MERGE_GAP_SEC, DiartDiarizer


def _engine() -> DiartDiarizer:
    d = DiartDiarizer()        # construction is torch-free (pipeline builds lazily)
    d._started = True
    d._raw = []
    d._open = {}
    d._t_final = 0.0
    return d


def _stitch(d, raw, *, close_all, t_final=None):
    d._raw = list(raw)
    if t_final is not None:
        d._t_final = t_final
    return d._ingest_and_finalize(close_all=close_all)


def test_contiguous_fragments_merge_into_one_span():
    d = _engine()
    raw = [(i * 0.5, i * 0.5 + 0.5, "speaker0") for i in range(6)]  # 0..3s contiguous, one speaker
    out = _stitch(d, raw, close_all=True)
    assert len(out) == 1
    assert (round(out[0].start, 2), round(out[0].end, 2)) == (0.0, 3.0)
    assert out[0].local_speaker == "speaker0"


def test_merge_gap_is_within_expected_band():
    # absolute pin (NOT relative to the constant, else the test adapts to a mutated value): the
    # quiet-close gap must sit in (0.3s, 2.0s) — a 2.0s silence splits, a 0.3s gap bridges. This
    # kills both MERGE_GAP_SEC=huge (2.0s wouldn't split) and MERGE_GAP_SEC≈0 (0.3s would split).
    assert 0.3 < MERGE_GAP_SEC < 2.0


def test_two_second_gap_splits_the_span():
    d = _engine()
    raw = [(0.0, 1.0, "speaker0"), (3.0, 4.0, "speaker0")]   # 2.0s silence between runs
    out = _stitch(d, raw, close_all=True)
    assert len(out) == 2, "a 2s silence must split (kills MERGE_GAP_SEC=huge)"
    assert round(out[0].end, 2) == 1.0


def test_sub_threshold_gap_keeps_one_span():
    d = _engine()
    raw = [(0.0, 1.0, "speaker0"), (1.3, 2.3, "speaker0")]   # 0.3s gap — under the 0.6s default
    out = _stitch(d, raw, close_all=True)
    assert len(out) == 1, "a 0.3s gap must bridge (kills MERGE_GAP_SEC≈0)"


def test_max_span_is_within_expected_band():
    # absolute pin: the long-turn chop length must be a sane few-seconds-to-a-minute value.
    assert 2.0 < MAX_SPAN_SEC < 60.0


def test_long_turn_is_chopped_at_max_span():
    # a single uninterrupted turn longer than MAX_SPAN_SEC must be chopped into multiple segments,
    # none far exceeding MAX_SPAN_SEC (kills MAX_SPAN_SEC=0.001 and MAX_SPAN_SEC=huge).
    d = _engine()
    total = MAX_SPAN_SEC * 2 + 2.0
    n = int(total / 0.5)
    raw = [(i * 0.5, i * 0.5 + 0.5, "speaker0") for i in range(n)]
    out = _stitch(d, raw, close_all=True)
    assert len(out) >= 2, "a turn > MAX_SPAN_SEC must be chopped"
    assert max(s.end - s.start for s in out) <= MAX_SPAN_SEC + 0.5


def test_deferred_close_only_after_quiet(monkeypatch):
    # without close_all, an open span finalizes only once confirmed time has moved past it by the gap.
    d = _engine()
    out_open = _stitch(d, [(0.0, 1.0, "speaker0")], close_all=False, t_final=1.0)
    assert out_open == []                       # still open — not yet quiet past MERGE_GAP_SEC
    # advance confirmed time well past the span end → the deferred close fires
    out_closed = d._ingest_and_finalize(close_all=False)
    d._t_final = 1.0 + MERGE_GAP_SEC + 1.0
    out_closed = d._ingest_and_finalize(close_all=False)
    assert [(round(s.start, 2), round(s.end, 2)) for s in out_closed] == [(0.0, 1.0)]
