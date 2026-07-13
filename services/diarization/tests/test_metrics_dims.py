"""Tests for the per-experiment (policy/run) context stamping on emitted metric samples.

Written from the behavior spec of `diarization.metrics` — NOT reverse-engineered from the impl.

Contract under test:
  - `metrics.set_context(policy, run)` records a policy/run context.
  - hot-path `metrics.note_rtf(v)` records an RTF value (no-op unless `metrics.enabled()`).
  - `metrics._drain_window()` snapshots+resets the window, returning wire-shaped message dicts.
    An RTF value yields at least one dict of shape
    {"kind":"sample","source":"diart","metric":"rtf","value":<float>, ...}.
  These returned dicts ARE the wire payload (serialized + XADD'd downstream).
"""
from __future__ import annotations

import pytest

from diarization import metrics


@pytest.fixture(autouse=True)
def _reset_metrics_state():
    """Isolate module state: clear the context and drain any leftover window before each test.

    `_drain_window` resets the aggregation window but NOT the context, so we clear `_ctx`
    ourselves to prevent cross-test policy/run leakage.
    """
    metrics._ctx.clear()
    metrics._rtf.clear()     # rtf is a ROLLING window (drain prunes by age, not clears) — reset for isolation
    metrics._drain_window()  # discard anything left from a prior test
    yield
    metrics._ctx.clear()
    metrics._rtf.clear()
    metrics._drain_window()


def _rtf_sample(msgs):
    """Return the single wire message that is the plain `rtf` sample (not rtf_p95/rtf_max)."""
    matches = [
        m for m in msgs
        if m.get("kind") == "sample" and m.get("source") == "diart" and m.get("metric") == "rtf"
    ]
    assert len(matches) == 1, f"expected exactly one rtf sample, got {matches!r} in {msgs!r}"
    return matches[0]


def test_enabled_by_default():
    # Sanity: recording is a no-op unless enabled(); the default config REDIS_URL is a non-empty
    # URL string, so recording must work without a running Redis.
    assert metrics.enabled() is True


def test_rtf_sample_stamped_with_context():
    # (a) STAMPED: context set before recording → drained rtf sample carries policy/run dims.
    metrics.set_context("test-x", "run-1")
    metrics.note_rtf(0.8, 1.0)

    msgs = metrics._drain_window()
    sample = _rtf_sample(msgs)

    assert sample["value"] == pytest.approx(0.8)
    assert sample.get("dims") == {"policy": "test-x", "run": "run-1"}


def test_rtf_sample_not_stamped_without_context():
    # (b) NOT STAMPED: no context set → drained rtf sample must NOT carry policy/run dims.
    metrics.note_rtf(0.8, 1.0)

    msgs = metrics._drain_window()
    sample = _rtf_sample(msgs)

    assert sample["value"] == pytest.approx(0.8)
    dims = sample.get("dims") or {}
    assert "policy" not in dims
    assert "run" not in dims
