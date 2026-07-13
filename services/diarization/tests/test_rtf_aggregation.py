"""Independent test suite for the rewritten RTF metric aggregation (`metrics._rtf_samples`).

Written from the BEHAVIOR SPEC — not reverse-engineered from the impl — to catch math bugs the
implementer might have missed. `_rtf_samples(entries)` takes a list of
`(t_monotonic, compute_sec, audio_sec)` tuples and returns wire-shaped sample dicts:

  - `rtf`     = DURATION-WEIGHTED Σcompute / Σaudio over all entries (the TRUE real-time factor).
  - `rtf_p95` = p95 of per-1-second-bucket RTFs (entries bucketed by `int(t)`; each bucket's
                RTF = Σcompute_in_bucket / Σaudio_in_bucket).
  - `rtf_max` = max of per-1-second-bucket RTFs.
  - returns `[]` when total audio <= 0.

The two bugs this rewrite fixes (these tests prove they're gone):
  1. No 2x inflation / frame-size independence: OLD metric divided each call by its frame duration,
     so a 0.5s frame carrying a 1.0s-step forward pass read 2x too high. Duration-weighting must give
     the SAME rtf regardless of how the (compute, audio) totals are split across entries/frame-sizes.
  2. No 0-pollution: buffering calls have ~0 compute but real audio; trigger calls have real compute.
     The duration-weighted rtf must reflect total_compute/total_audio, NOT be dragged toward 0 by the
     many near-0 buffering calls (the old per-call median alternated 0<->high).
"""
from __future__ import annotations

import pytest

from diarization import metrics


# ── helpers ───────────────────────────────────────────────────────────────────

def _by_metric(samples: list[dict]) -> dict[str, float]:
    """Index returned wire samples by their `metric` name -> value."""
    return {s["metric"]: s["value"] for s in samples}


# ── #1 duration-weighted rtf (anti-0-pollution + anti-inflation) ───────────────

def test_rtf_is_duration_weighted_total_ratio():
    """rtf == Σcompute / Σaudio exactly. compute totals 7.0 over audio 10.0 -> 0.7."""
    # 10 audio-seconds worth of frames; total compute engineered to 7.0.
    # Mix realistic buffering (~0 compute) and trigger (real compute) frames.
    entries = []
    t = 100.0
    # 14 trigger frames @ 0.5s audio, 0.5 compute each -> compute 7.0, audio 7.0
    for i in range(14):
        entries.append((t + i * 0.5, 0.5, 0.5))
    # 6 buffering frames @ 0.5s audio, 0.0 compute -> compute 0.0, audio 3.0
    for i in range(6):
        entries.append((t + 7.0 + i * 0.5, 0.0, 0.5))
    total_c = sum(c for _t, c, _a in entries)
    total_a = sum(a for _t, _c, a in entries)
    assert total_c == pytest.approx(7.0)
    assert total_a == pytest.approx(10.0)

    got = _by_metric(metrics._rtf_samples(entries))
    assert got["rtf"] == pytest.approx(0.7)


def test_rtf_not_dragged_to_zero_by_buffering_calls():
    """Anti-0-pollution: alternating buffering (0.001,0.5) and trigger (0.7,0.5) frames over ~10s.

    rtf must equal Σc/Σa (~0.701), NOT the per-call median (~0.001 or ~0.7) nor a 2x-inflated
    value. The old per-call metric alternated 0<->high and its median collapsed toward the
    near-zero buffering calls.
    """
    entries = []
    t = 200.0
    n = 20  # 10 buffering + 10 trigger, spanning ~10s at 0.5s cadence
    for i in range(n):
        if i % 2 == 0:
            entries.append((t + i * 0.5, 0.001, 0.5))   # buffering
        else:
            entries.append((t + i * 0.5, 0.7, 0.5))      # trigger
    total_c = sum(c for _t, c, _a in entries)
    total_a = sum(a for _t, _c, a in entries)
    expected = total_c / total_a  # (10*0.001 + 10*0.7) / (20*0.5) = 7.01/10 = 0.701

    got = _by_metric(metrics._rtf_samples(entries))
    assert got["rtf"] == pytest.approx(expected)
    assert got["rtf"] == pytest.approx(0.701)

    # Must NOT be the per-call median (would be ~the midpoint between 0.001 and 0.7 depending on
    # tie handling; concretely _pctl(...,50) over these ratios lands at 0.002 or 1.4). Assert it's
    # solidly in the duration-weighted band and far from both failure modes.
    per_call_ratios = sorted(c / a for _t, c, a in entries)  # [0.002]*10 + [1.4]*10
    per_call_median = per_call_ratios[min(len(per_call_ratios) - 1,
                                          int(round(0.5 * (len(per_call_ratios) - 1))))]
    assert got["rtf"] != pytest.approx(per_call_median)      # not the median-of-ratios bug
    assert got["rtf"] != pytest.approx(1.4)                  # not the 2x-inflated per-call value
    assert got["rtf"] != pytest.approx(0.002)                # not dragged toward the buffering floor


# ── #2 frame-size independence (proves 2x bug is gone) ─────────────────────────

def test_rtf_frame_size_independent():
    """Same total compute+audio split differently -> identical rtf.

    List A: one 1.0s frame carrying 0.8 compute.
    List B: two 0.5s frames carrying 0.4 compute each.
    Both total compute=0.8, audio=1.0 -> rtf 0.8. A bug dividing by per-entry frame duration
    (the OLD 2x-inflation bug) would give different numbers for A vs B.
    """
    list_a = [(300.0, 0.8, 1.0)]
    list_b = [(300.0, 0.4, 0.5), (300.5, 0.4, 0.5)]

    rtf_a = _by_metric(metrics._rtf_samples(list_a))["rtf"]
    rtf_b = _by_metric(metrics._rtf_samples(list_b))["rtf"]

    assert rtf_a == pytest.approx(0.8)
    assert rtf_b == pytest.approx(0.8)
    assert rtf_a == pytest.approx(rtf_b)


def test_rtf_frame_size_independent_uneven_split():
    """Stronger split: 4 uneven frames vs 1 frame, same totals -> same rtf."""
    single = [(400.0, 3.0, 2.0)]                          # rtf 1.5
    split = [
        (400.0, 0.5, 0.2),
        (400.1, 1.0, 0.8),
        (400.2, 1.0, 0.5),
        (400.3, 0.5, 0.5),
    ]  # Σc=3.0, Σa=2.0 -> rtf 1.5
    r1 = _by_metric(metrics._rtf_samples(single))["rtf"]
    r2 = _by_metric(metrics._rtf_samples(split))["rtf"]
    assert r1 == pytest.approx(1.5)
    assert r2 == pytest.approx(1.5)
    assert r1 == pytest.approx(r2)


# ── #3 per-second bucket tail (rtf_max / rtf_p95 are per-BUCKET) ────────────────

def test_rtf_max_is_worst_second_bucket():
    """rtf_max == the worst per-1s-bucket Σc/Σa, NOT the worst single entry ratio.

    Three distinct int(t) seconds:
      second 10: compute 0.5 over audio 1.0 -> bucket rtf 0.5
      second 11: compute 0.6 over audio 1.0 -> bucket rtf 0.6
      second 12: compute 2.0 over audio 1.0 -> bucket rtf 2.0  (clearly worst)
    Inside the worst second we split into two frames so a per-ENTRY p95/max bug would see a
    different (higher-variance) distribution than the per-bucket aggregate.
    """
    entries = [
        (10.0, 0.25, 0.5), (10.5, 0.25, 0.5),   # sec 10 -> 0.5/1.0 = 0.5
        (11.0, 0.30, 0.5), (11.5, 0.30, 0.5),   # sec 11 -> 0.6/1.0 = 0.6
        (12.0, 1.0, 0.5),  (12.5, 1.0, 0.5),    # sec 12 -> 2.0/1.0 = 2.0 (worst)
    ]
    got = _by_metric(metrics._rtf_samples(entries))
    assert got["rtf_max"] == pytest.approx(2.0)

    # A per-entry max would ALSO be 2.0 here (each worst-second frame is 1.0/0.5=2.0), so add a
    # discriminating case below where per-entry vs per-bucket clearly diverge.


def test_rtf_max_per_bucket_not_per_entry():
    """Discriminate per-bucket vs per-entry: within one second, a spiky frame + a cheap frame.

    Second 20: frame A = (1.0 compute, 0.1 audio) ratio 10.0; frame B = (0.0 compute, 0.9 audio)
               ratio 0.0. Per-BUCKET rtf = 1.0/1.0 = 1.0. A per-ENTRY max/p95 bug would report
               ~10.0 (the spiky frame). Other seconds are tame so 1.0 is the true worst bucket.
    """
    entries = [
        (20.0, 1.0, 0.1), (20.5, 0.0, 0.9),   # sec 20 -> bucket 1.0/1.0 = 1.0  (per-entry max 10.0)
        (21.0, 0.2, 0.5), (21.5, 0.2, 0.5),   # sec 21 -> 0.4/1.0 = 0.4
        (22.0, 0.1, 0.5), (22.5, 0.1, 0.5),   # sec 22 -> 0.2/1.0 = 0.2
    ]
    got = _by_metric(metrics._rtf_samples(entries))
    assert got["rtf_max"] == pytest.approx(1.0)     # per-bucket, NOT the 10.0 per-entry spike
    assert got["rtf_max"] != pytest.approx(10.0)


def test_rtf_p95_is_bucket_level_and_ge_median():
    """rtf_p95 is computed over per-bucket RTFs and sits >= the median bucket.

    Five buckets with bucket-rtfs [0.2, 0.4, 0.6, 0.8, 3.0]; the worst (3.0) is a per-second
    aggregate. p95 must be a bucket value >= the median bucket (0.6) and must not exceed max.
    """
    entries = [
        (30.0, 0.1, 0.5), (30.5, 0.1, 0.5),   # 0.2/1.0 = 0.2
        (31.0, 0.2, 0.5), (31.5, 0.2, 0.5),   # 0.4
        (32.0, 0.3, 0.5), (32.5, 0.3, 0.5),   # 0.6  (median bucket)
        (33.0, 0.4, 0.5), (33.5, 0.4, 0.5),   # 0.8
        (34.0, 1.5, 0.5), (34.5, 1.5, 0.5),   # 3.0  (worst)
    ]
    got = _by_metric(metrics._rtf_samples(entries))
    median_bucket = 0.6
    assert got["rtf_p95"] >= median_bucket
    assert got["rtf_p95"] <= got["rtf_max"]
    assert got["rtf_max"] == pytest.approx(3.0)
    # p95 must be drawn from the set of bucket rtfs (not an interpolated/per-entry value).
    assert any(got["rtf_p95"] == pytest.approx(v) for v in (0.2, 0.4, 0.6, 0.8, 3.0))


# ── #4 empty / zero-audio ──────────────────────────────────────────────────────

def test_empty_entries_returns_empty():
    assert metrics._rtf_samples([]) == []


def test_zero_total_audio_returns_empty():
    """All-zero audio -> [] (guards div-by-zero even with nonzero compute)."""
    entries = [(50.0, 0.7, 0.0), (50.5, 0.3, 0.0)]
    assert metrics._rtf_samples(entries) == []


def test_negative_total_audio_returns_empty():
    """total_a <= 0 guard is <=, not just ==."""
    entries = [(50.0, 0.1, -1.0)]
    assert metrics._rtf_samples(entries) == []


# ── #5 wire shape ──────────────────────────────────────────────────────────────

def test_returns_exactly_three_metrics_with_correct_shape():
    entries = [(60.0, 0.5, 1.0), (61.0, 0.5, 1.0)]
    samples = metrics._rtf_samples(entries)
    assert isinstance(samples, list)
    assert len(samples) == 3

    metric_names = [s["metric"] for s in samples]
    assert metric_names == ["rtf", "rtf_p95", "rtf_max"]

    for s in samples:
        assert s["kind"] == "sample"
        assert s["source"] == "diart"
        assert isinstance(s["value"], float)
        assert set(s.keys()) == {"kind", "source", "metric", "value"}


def test_rtf_max_falls_back_to_rtf_when_no_positive_buckets():
    """Edge: audio positive overall but no bucket has audio>0 is impossible (total_a=Σbucket_a),
    so instead assert the documented fallback path is internally consistent: with a single entry
    rtf_max equals rtf."""
    entries = [(70.0, 0.9, 1.0)]
    got = _by_metric(metrics._rtf_samples(entries))
    assert got["rtf"] == pytest.approx(0.9)
    assert got["rtf_max"] == pytest.approx(0.9)
    assert got["rtf_p95"] == pytest.approx(0.9)
