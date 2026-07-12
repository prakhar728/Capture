"""Independent tests for eval_diart_real's pure gold parsers — parse_rttm / parse_uem /
clip_regions. These three hold the real eval logic; they are tested here WITHOUT running diart
or pyannote scoring, using tiny inline RTTM/UEM strings for precise-value assertions plus one
sanity check against the real AMI ES2004a fixtures.

Style mirrors tests/test_bench_rtf_trend.py (plain pytest, __future__ import, import module under
test). Assertions are chosen to go RED under plausible parser bugs — see the ADVERSARIAL comments
marking exactly which assertion catches which mutation (confirmed by mutating the real function,
running, observing RED, then reverting).
"""
from __future__ import annotations

import os

import pytest

from tools import eval_diart_real as m

_HERE = os.path.dirname(os.path.abspath(__file__))
# services/diarization/tests -> repo has FPM at ../../../FPM relative to services/diarization
_SERVICE_ROOT = os.path.dirname(_HERE)
_REAL_RTTM = os.path.join(
    _SERVICE_ROOT, "..", "..", "..", "FPM", "eval_data",
    "AMI-diarization-setup", "only_words", "rttms", "test", "ES2004a.rttm",
)
_REAL_UEM = os.path.join(
    _SERVICE_ROOT, "..", "..", "..", "FPM", "eval_data",
    "AMI-diarization-setup", "uems", "test", "ES2004a.uem",
)


# ── parse_rttm ────────────────────────────────────────────────────────────────────────────────

def test_parse_rttm_end_is_start_plus_dur(tmp_path):
    """CRITICAL: end must be start+dur, NOT dur, and NOT the raw field. Fields per row are
    SPEAKER <uri> <chan> <start> <dur> <NA> <NA> <spk> <NA> <NA>."""
    p = tmp_path / "a.rttm"
    p.write_text(
        "SPEAKER ES2004a 1 0.37 1.39 <NA> <NA> MEO015 <NA> <NA>\n"
        "SPEAKER ES2004a 1 10.99 3.54 <NA> <NA> FEE013 <NA> <NA>\n"
    )
    turns = m.parse_rttm(str(p))
    assert len(turns) == 2
    # ADVERSARIAL (end=dur mutation `end = float(f[4])`): this asserts end == start+dur == 1.76.
    # Under the mutation end would be 1.39 (the dur), so this assertion goes RED. <-- catches end=dur
    assert turns[0] == pytest.approx((0.37, 1.76, "MEO015"), abs=1e-9)  # noqa: F631 not a tuple-approx
    # explicit component checks so the failure is unambiguous under the end=dur mutation
    s0, e0, spk0 = turns[0]
    assert s0 == pytest.approx(0.37)          # start is f[3]
    assert e0 == pytest.approx(1.76)          # end is start+dur, NOT dur (1.39) and NOT f[4]
    assert e0 != pytest.approx(1.39)          # <-- directly rejects the end=float(f[4]) mutation
    assert spk0 == "MEO015"                   # speaker is f[7]
    # second row: 10.99 + 3.54 = 14.53
    s1, e1, spk1 = turns[1]
    assert (s1, e1, spk1) == pytest.approx((10.99, 14.53, "FEE013"))  # noqa: F631
    assert spk1 == "FEE013"


def test_parse_rttm_field_indices(tmp_path):
    """speaker is f[7] (not f[1]=uri, not f[2]=chan), start is f[3], dur is f[4]. Distinct
    numeric values in every column so a wrong index is caught."""
    p = tmp_path / "idx.rttm"
    # uri=URI chan=9  start=2.5 dur=4.0  spk=SPKR7
    p.write_text("SPEAKER URI 9 2.5 4.0 <NA> <NA> SPKR7 <NA> <NA>\n")
    (start, end, spk), = m.parse_rttm(str(p))
    assert start == pytest.approx(2.5)     # f[3], not chan(9) or uri
    assert end == pytest.approx(6.5)       # 2.5 + 4.0
    assert spk == "SPKR7"                   # f[7], not "URI"(f[1]) nor "9"(f[2])


def test_parse_rttm_skips_non_speaker_blank_comment_short(tmp_path):
    p = tmp_path / "skip.rttm"
    p.write_text(
        "\n"                                                       # blank
        "   \n"                                                    # whitespace-only
        "; this is a comment line\n"                              # comment (first field != SPEAKER)
        "SPEECH ES2004a 1 0.0 5.0 <NA> <NA> X <NA> <NA>\n"        # non-SPEAKER type
        "SPEAKER ES2004a 1 1.0 2.0 <NA>\n"                        # too short (<8 fields)
        "SPEAKER ES2004a 1 3.0 1.5 <NA> <NA> GOOD <NA> <NA>\n"    # the only valid row
    )
    turns = m.parse_rttm(str(p))
    assert turns == [pytest.approx((3.0, 4.5, "GOOD"))]  # noqa: F631
    assert len(turns) == 1


def test_parse_rttm_drops_nonpositive_duration(tmp_path):
    p = tmp_path / "dur.rttm"
    p.write_text(
        "SPEAKER ES2004a 1 0.0 0.0 <NA> <NA> ZERO <NA> <NA>\n"    # dur == 0 -> dropped
        "SPEAKER ES2004a 1 5.0 -2.0 <NA> <NA> NEG <NA> <NA>\n"    # dur < 0  -> dropped
        "SPEAKER ES2004a 1 7.0 0.5 <NA> <NA> KEEP <NA> <NA>\n"    # dur > 0  -> kept
    )
    turns = m.parse_rttm(str(p))
    assert [t[2] for t in turns] == ["KEEP"]
    assert turns[0] == pytest.approx((7.0, 7.5, "KEEP"))  # noqa: F631


# ── parse_uem ─────────────────────────────────────────────────────────────────────────────────

def test_parse_uem_fields_and_end_gt_start_filter(tmp_path):
    """Rows are <uri> <chan> <tstart> <tend>. A row with end <= start must be skipped."""
    p = tmp_path / "a.uem"
    p.write_text(
        "ES2004a 1 0.000 1049.354687\n"      # valid
        "ES2004a 1 10.0 10.0\n"              # end == start -> skipped
        "ES2004a 1 20.0 15.0\n"             # end <  start -> skipped
        "ES2004a 1 30.0 45.0\n"             # valid
        "ES2004a 1 50.0\n"                 # too short (<4) -> skipped
        "ES2004a 1 aa bb\n"                # non-numeric -> skipped (ValueError)
    )
    regions = m.parse_uem(str(p))
    # ADVERSARIAL (drop the `end > start` guard): the two degenerate rows (10==10, 20>15) would
    # leak in, making len 4 and including (10.0,10.0)/(20.0,15.0). <-- catches missing end>start filter
    assert regions == [pytest.approx((0.0, 1049.354687)), pytest.approx((30.0, 45.0))]  # noqa: F631
    assert len(regions) == 2
    assert (10.0, 10.0) not in regions      # zero-length region rejected
    assert (20.0, 15.0) not in regions      # inverted region rejected
    # field indices: tstart=f[2], tend=f[3]
    assert regions[1] == pytest.approx((30.0, 45.0))  # noqa: F631


# ── clip_regions ──────────────────────────────────────────────────────────────────────────────

def test_clip_regions_none_and_nonpositive_unchanged():
    regions = [(0.0, 10.0), (20.0, 30.0)]
    assert m.clip_regions(regions, None) == regions       # None -> unchanged
    assert m.clip_regions(regions, 0) == regions          # 0 -> unchanged
    assert m.clip_regions(regions, -5) == regions         # <0 -> unchanged
    # returns a new list (does not alias) but equal content
    assert m.clip_regions(regions, None) is not regions


def test_clip_regions_positive_straddling_and_fully_past():
    regions = [(0.0, 100.0), (200.0, 400.0), (250.0, 260.0)]
    out = m.clip_regions(regions, 300.0)
    # region 1 fully inside -> unchanged; region 2 straddles 300 -> clipped to (200,300);
    # region 3 fully inside -> unchanged. None fully past here.
    assert out == [(0.0, 100.0), (200.0, 300.0), (250.0, 260.0)]
    # ADVERSARIAL (straddling not clipped, e.g. keep e unchanged): out[1] would be (200,400).
    # This asserts it was clipped to max_seconds. <-- catches straddle-not-clipped
    assert out[1] == (200.0, 300.0)
    assert out[1][1] == 300.0


def test_clip_regions_drops_fully_past_cut():
    regions = [(0.0, 50.0), (100.0, 200.0), (150.0, 160.0)]
    out = m.clip_regions(regions, 60.0)
    # (0,50) kept; (100,200) fully past 60 -> dropped; (150,160) fully past -> dropped.
    assert out == [(0.0, 50.0)]
    # a region starting exactly at the cut yields e2==s (60==60) -> not e2>s -> dropped
    assert m.clip_regions([(60.0, 70.0)], 60.0) == []


def test_clip_regions_boundary_exact_end():
    # region ending exactly at cut is kept unchanged (e2 = min(70,70) = 70 > start)
    assert m.clip_regions([(10.0, 70.0)], 70.0) == [(10.0, 70.0)]


# ── real-fixture sanity check (read-only) ───────────────────────────────────────────────────────

@pytest.mark.skipif(not os.path.exists(_REAL_RTTM), reason="AMI ES2004a fixtures not present")
def test_real_es2004a_fixtures_sanity():
    turns = m.parse_rttm(_REAL_RTTM)
    assert len(turns) > 100                                  # a real meeting has many turns
    # first RTTM row: SPEAKER ES2004a 1 0.37 1.39 ... MEO015 -> (0.37, 0.37+1.39, "MEO015")
    assert turns[0] == pytest.approx((0.37, 1.76, "MEO015"))  # noqa: F631
    # all durations positive (end > start) after the drop filter
    assert all(e > s for s, e, _ in turns)

    regions = m.parse_uem(_REAL_UEM)
    assert regions == [pytest.approx((0.0, 1049.354687))]     # noqa: F631
    assert regions[0][1] > regions[0][0]
