"""Direct unit tests for the linker's centroid math (classify + Voiceprint).

The mutation audit showed `classify`'s open-set decision (MATCH / LOW / UNKNOWN / AMBIGUOUS) was only
tested indirectly through `_EphemeralSpeakerLinker.assign`, whose own score floor masked a
"classify always MATCH" mutation. These pin classify's threshold branches against crafted centroid
banks, and the Voiceprint centroid maintenance the linker relies on, so the decision logic is
load-bearing on its own.
"""
import math

import numpy as np

from diarization.config import AMBIGUOUS_MARGIN, MATCH_ACCEPT, MATCH_REJECT
from diarization.linker_math import Voiceprint, calibrate, classify


def _unit_with_cos(c: float) -> np.ndarray:
    """A 2-D unit vector whose cosine with the query [1,0] is exactly `c`."""
    return np.array([c, math.sqrt(max(0.0, 1.0 - c * c))], dtype=np.float32)


QUERY = np.array([1.0, 0.0], dtype=np.float32)


def test_empty_bank_is_unknown():
    r = classify(QUERY, {})
    assert r.decision == "UNKNOWN" and r.voiceprint_id is None and r.score == -1.0


def test_strong_match_returns_match_with_id():
    r = classify(QUERY, {"a": _unit_with_cos(0.9)})
    assert r.decision == "MATCH" and r.voiceprint_id == "a"
    assert r.score > MATCH_ACCEPT


def test_below_reject_is_unknown():
    r = classify(QUERY, {"a": _unit_with_cos(MATCH_REJECT - 0.1)})
    assert r.decision == "UNKNOWN" and r.voiceprint_id is None


def test_between_reject_and_accept_is_low_not_match():
    # single centroid (no rival) between the two thresholds → LOW (named-match withheld)
    mid = (MATCH_REJECT + MATCH_ACCEPT) / 2.0
    r = classify(QUERY, {"a": _unit_with_cos(mid)})
    assert r.decision == "LOW" and r.voiceprint_id is None


def test_close_rivals_are_ambiguous():
    # two centroids within AMBIGUOUS_MARGIN of each other, both above accept → AMBIGUOUS (no id)
    best = MATCH_ACCEPT + 0.15
    r = classify(QUERY, {"a": _unit_with_cos(best), "b": _unit_with_cos(best - AMBIGUOUS_MARGIN / 2)})
    assert r.decision == "AMBIGUOUS" and r.voiceprint_id is None


def test_clear_winner_over_rival_is_match():
    best = MATCH_ACCEPT + 0.20
    r = classify(QUERY, {"a": _unit_with_cos(best), "b": _unit_with_cos(best - AMBIGUOUS_MARGIN - 0.05)})
    assert r.decision == "MATCH" and r.voiceprint_id == "a"


def test_calibrate_is_monotonic_in_zero_one():
    lo, hi = calibrate(-1.0), calibrate(1.0)
    assert 0.0 <= lo < hi <= 1.0
    assert calibrate(0.0) == calibrate(0.0)  # deterministic


# ── Voiceprint centroid maintenance (what the linker accumulates per global id) ──


def test_centroid_is_l2_normalized_mean():
    vp = Voiceprint("g0", "_link_")
    vp.add_exemplar(np.array([3.0, 0.0], dtype=np.float32))
    vp.add_exemplar(np.array([0.0, 4.0], dtype=np.float32))
    vp.recompute_centroid()
    assert vp.centroid.shape == (2,)
    assert abs(float(np.linalg.norm(vp.centroid)) - 1.0) < 1e-5


def test_recompute_without_exemplars_is_noop():
    vp = Voiceprint("g0", "_link_")
    vp.recompute_centroid()                  # no exemplars → centroid stays empty
    assert vp.centroid.size == 0


def test_best_match_score_uses_centroid_when_no_subcentroids():
    vp = Voiceprint("g0", "_link_")
    vp.add_exemplar(np.array([1.0, 0.0], dtype=np.float32))
    vp.recompute_centroid()
    assert vp.best_match_score(np.array([1.0, 0.0], dtype=np.float32)) > 0.99
