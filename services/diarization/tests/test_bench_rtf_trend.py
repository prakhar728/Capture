"""Track 0 — bench_rtf.trend() H1-vs-H2 diagnostic (pure math, no diart run needed).

The trend helper is extracted from bench_rtf's RESULT block so the slope logic is unit-testable
without feeding real audio through diart. A monotonically rising per-step-ms series must yield a
positive slope (H2: diart state growth); a flat series must yield slope ≈ 0 (H1: pure compounding).
"""
from __future__ import annotations

import numpy as np
import pytest

import bench_rtf


def test_trend_slope_on_synthetic():
    step = 0.5

    # rising series → positive slope
    rising = np.arange(100, dtype=float) * 3.0 + 50.0   # 50, 53, 56, ...
    tr = bench_rtf.trend(rising, step)
    assert tr["slope_ms_per_step"] > 0
    assert tr["slope_ms_per_60s"] > 0
    assert len(tr["deciles"]) == 10
    # deciles are index-ordered, so a rising series' deciles must be monotonically increasing
    assert tr["deciles"] == sorted(tr["deciles"])

    # flat series → slope ≈ 0
    flat = np.full(100, 42.0)
    trf = bench_rtf.trend(flat, step)
    assert trf["slope_ms_per_step"] == pytest.approx(0.0, abs=1e-9)
    assert trf["slope_ms_per_60s"] == pytest.approx(0.0, abs=1e-9)


def test_trend_slope_normalization():
    # slope_ms_per_60s = slope_ms_per_step * (60/step): halving step doubles the per-60s slope.
    rising = np.arange(60, dtype=float)
    t_half = bench_rtf.trend(rising, 0.5)
    t_one = bench_rtf.trend(rising, 1.0)
    assert t_half["slope_ms_per_60s"] == pytest.approx(2.0 * t_one["slope_ms_per_60s"])


def test_trend_degenerate_inputs():
    assert bench_rtf.trend([], 0.5)["slope_ms_per_step"] == 0.0
    one = bench_rtf.trend([5.0], 0.5)
    assert one["slope_ms_per_step"] == 0.0
    assert one["deciles"] == [5.0]


def test_rss_slope_rising_flat_and_normalization():
    # rising RSS (audio_sec, rss_mb): +2 MB every 5 s of audio → +24 MB/min
    rising = [(5.0 * i, 100.0 + 2.0 * i) for i in range(13)]   # 0..60s, 100->124 MB
    rs = bench_rtf.rss_slope(rising)
    assert rs["n"] == 13
    assert rs["first_mb"] == 100 and rs["last_mb"] == 124 and rs["peak_mb"] == 124
    assert rs["slope_mb_per_min"] == pytest.approx(24.0, abs=1e-6)   # 2 MB / 5 s = 24 MB/min

    # flat RSS → slope ≈ 0, peak == the level
    flat = [(5.0 * i, 640.0) for i in range(13)]
    rf = bench_rtf.rss_slope(flat)
    assert rf["slope_mb_per_min"] == pytest.approx(0.0, abs=1e-9)
    assert rf["peak_mb"] == 640


def test_rss_slope_drops_sentinels_and_degenerate():
    # -1 sentinels (RSS unavailable) are dropped, not fit
    mixed = [(0.0, -1), (5.0, 200.0), (10.0, 210.0)]
    rs = bench_rtf.rss_slope(mixed)
    assert rs["n"] == 2 and rs["first_mb"] == 200 and rs["last_mb"] == 210
    assert rs["slope_mb_per_min"] == pytest.approx(120.0, abs=1e-6)   # +10 MB / 5 s

    # degenerate: empty / single valid point → 0.0 slope, no raise
    assert bench_rtf.rss_slope([])["slope_mb_per_min"] == 0.0
    assert bench_rtf.rss_slope([])["peak_mb"] == -1
    one = bench_rtf.rss_slope([(0.0, 512.0)])
    assert one["slope_mb_per_min"] == 0.0 and one["peak_mb"] == 512


def test_truncate_audio():
    sig = np.arange(bench_rtf.SR * 20, dtype=np.float32)   # 20 s @16k
    assert len(bench_rtf.truncate_audio(sig, None)) == len(sig)      # None → unchanged
    assert len(bench_rtf.truncate_audio(sig, 0)) == len(sig)         # <=0 → unchanged
    assert len(bench_rtf.truncate_audio(sig, 5)) == bench_rtf.SR * 5  # 5 s
    assert len(bench_rtf.truncate_audio(sig, 999)) == len(sig)       # beyond end → unchanged


def test_load_wav_guards_and_truncation(tmp_path):
    import soundfile as sf
    ok = tmp_path / "mono16k.wav"
    sf.write(ok, np.zeros(bench_rtf.SR * 8, dtype=np.float32), bench_rtf.SR)   # 8 s mono 16k
    assert len(bench_rtf.load_wav(str(ok))) == bench_rtf.SR * 8
    assert len(bench_rtf.load_wav(str(ok), max_seconds=3)) == bench_rtf.SR * 3  # truncation path

    stereo = tmp_path / "stereo.wav"
    sf.write(stereo, np.zeros((bench_rtf.SR, 2), dtype=np.float32), bench_rtf.SR)
    with pytest.raises(ValueError, match="mono"):
        bench_rtf.load_wav(str(stereo))

    wrong_sr = tmp_path / "sr8k.wav"
    sf.write(wrong_sr, np.zeros(8000, dtype=np.float32), 8000)
    with pytest.raises(ValueError, match="Hz"):
        bench_rtf.load_wav(str(wrong_sr))


def test_rss_to_mb_platform_normalization(monkeypatch):
    """ru_maxrss is KB on Linux, bytes on macOS — _rss_to_mb must yield MB on both, feeding the
    DIART-SWEEP log's ram_peak (the 8 GB CVM must not OOM). 0/negative → -1 sentinel."""
    monkeypatch.setattr(bench_rtf.sys, "platform", "linux")
    assert bench_rtf._rss_to_mb(500 * 1024) == 500        # 500 MB expressed in KB
    monkeypatch.setattr(bench_rtf.sys, "platform", "darwin")
    assert bench_rtf._rss_to_mb(500 * 1024 * 1024) == 500  # 500 MB expressed in bytes
    assert bench_rtf._rss_to_mb(0) == -1
    assert bench_rtf._rss_to_mb(-1) == -1


def test_peak_rss_mb_is_positive():
    # the live process has a real RSS → a positive MB figure (not the -1 failure sentinel)
    assert bench_rtf.peak_rss_mb() > 0
