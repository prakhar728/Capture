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
