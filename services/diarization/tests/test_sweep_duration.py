"""DIART-DURATION-SWEEP runner — pure parsers + dry-run log/resume (no diart run needed)."""
from __future__ import annotations

import json

from tools import sweep_diart_duration as sd

_BENCH = """
========== RESULT ==========
  audio processed : 300.0 s  (300 steps of 1.0s)
  RTF (cumulative): 0.61   <-- >1.0 means it CAN'T keep up
  per-step ms     : p50=550  p95=700  max=900
  peak rss        : 640 MB
============================
---------- TREND (H1 flat vs H2 rising) ----------
  slope           : 0.012 ms/step  (0.7 ms per 60 s of audio)
---------- RSS OVER TIME (diart RAM vs duration) ----------
  growth slope    : 1.30 MB per min of audio
"""


def test_parse_bench_extracts_all_fields():
    r = sd.parse_bench(_BENCH)
    assert r["rtf"] == 0.61
    assert r["rss_peak_mb"] == 640
    assert r["rss_slope_mb_per_min"] == 1.30
    assert r["rtf_slope_ms_per_60s"] == 0.7


def test_parse_bench_missing_fields_none():
    r = sd.parse_bench("garbage, no result block")
    assert r["rtf"] is None and r["rss_peak_mb"] is None
    assert r["rss_slope_mb_per_min"] is None and r["rtf_slope_ms_per_60s"] is None


def test_parse_bench_negative_slope():
    # RSS can go DOWN (allocator release) → slope must parse a negative number, not drop the sign
    txt = "growth slope    : -3.50 MB per min of audio"
    assert sd.parse_bench(txt)["rss_slope_mb_per_min"] == -3.5


def test_parse_der():
    line = ('RESULT {"engine": "diart", "DER": 0.3125, '
            '"hyp_speakers": ["speaker0","speaker1"], "ref_speakers": ["A","B","C","D"]}')
    r = sd.parse_der(line)
    assert r["der"] == 0.3125 and r["hyp_speakers"] == 2 and r["ref_speakers"] == 4
    assert sd.parse_der("no result here")["der"] is None
    assert sd.parse_der("RESULT {bad json")["der"] is None


def test_dur_label():
    assert sd.dur_label(0) == "full"
    assert sd.dur_label(None) == "full"
    assert sd.dur_label(300) == "5min"
    assert sd.dur_label(900) == "15min"
    assert sd.dur_label(90) == "90s"


def test_dry_run_logs_and_resumes(tmp_path):
    log = tmp_path / "d.log"
    rc = sd.main(["--wav", "x", "--rttm", "y", "--uem", "z",
                  "--durations", "300", "0", "--configs", "winner-1.0-4",
                  "--dry-run", "--log", str(log)])
    assert rc == 0
    rows = [json.loads(l) for l in log.read_text().splitlines() if l and not l.startswith("#")]
    assert {r["cell"] for r in rows} == {"winner-1.0-4@5min", "winner-1.0-4@full"}
    assert sd.logged_cells(str(log)) == {"winner-1.0-4@5min", "winner-1.0-4@full"}

    # resume: re-running skips both (idempotent — no new rows)
    sd.main(["--wav", "x", "--rttm", "y", "--uem", "z", "--durations", "300", "0",
             "--configs", "winner-1.0-4", "--dry-run", "--log", str(log)])
    rows2 = [l for l in log.read_text().splitlines() if l and not l.startswith("#")]
    assert len(rows2) == 2
