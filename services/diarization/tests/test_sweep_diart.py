"""DIART-SWEEP runner — parse + log + resume (no real diart run; --dry-run path only).

The sweep runner's job is measurement plumbing: parse a bench_rtf RESULT block into a record, append
one JSON line per cell to an append-only log, and skip cells already logged (idempotent/resumable).
These tests exercise that plumbing with sentinel/dry-run data — the real bench must run on the CVM.
"""
from __future__ import annotations

import json
import os

from tools import sweep_diart

_BENCH_SAMPLE = """\
[bench] OMP_NUM_THREADS=4 torch_threads=4 step=1.0s latency=1.0s device=cpu
[bench] warm-up feed (model load): 1200 ms

========== RESULT ==========
  audio processed : 59.0 s  (59 steps of 1.0s)
  wall time       : 12.4 s
  RTF (cumulative): 0.21   <-- >1.0 means it CAN'T keep up (lag grows)
  per-step ms     : p50=190  p95=410  max=880
  budget/step     : 1000 ms  (each step must finish under this for RTF<1)
  peak rss        : 742 MB
============================
"""


def test_parse_bench_output_derives_per_step_rtf():
    p = sweep_diart.parse_bench_output(_BENCH_SAMPLE)
    assert p["rtf"] == 0.21
    assert p["rtf_p95"] == 0.41        # 410 ms / 1000 ms budget
    assert p["rtf_max"] == 0.88        # 880 ms / 1000 ms budget
    assert p["ram_peak_mb"] == 742


def test_parse_bench_output_missing_fields_are_none():
    p = sweep_diart.parse_bench_output("no result block here")
    assert p["rtf"] is None and p["rtf_p95"] is None and p["ram_peak_mb"] is None


def test_parse_eval_output_pulls_der():
    line = 'RESULT {"engine": "diart", "DER": 0.187, "peak_rss_mb": 690}'
    e = sweep_diart.parse_eval_output(line)
    assert e["der"] == 0.187
    assert e["eval_ram_peak_mb"] == 690


def test_parse_cell_env_reads_knobs():
    cell = os.path.join(sweep_diart.POLICIES_DIR, "test-diart-1.0-4-1.env")
    vals = sweep_diart.parse_cell_env(cell)
    assert vals["CAPTURE_DIART_STEP"] == "1.0"
    assert vals["OMP_NUM_THREADS"] == "4"
    assert vals["CAPTURE_DIARIZEN_BATCH"] == "1"


def test_dry_run_two_cells_logs_and_resumes(tmp_path):
    """A 2-cell --dry-run appends exactly 2 well-formed records; a re-run skips both (resume)."""
    log = str(tmp_path / "sweep.log")
    cells = ["test-diart-0.5-2-1", "test-diart-1.0-4-1"]

    rc = sweep_diart.main(["--dry-run", "--log", log, "--cells", *cells])
    assert rc == 0

    with open(log) as fh:
        body = [ln for ln in fh if ln.strip() and not ln.startswith("#")]
    assert len(body) == 2
    recs = [json.loads(ln) for ln in body]
    assert {r["cell"] for r in recs} == set(cells)
    for r in recs:
        # record shape is complete even in dry-run (metrics are sentinels, not fabricated numbers)
        for field in ("ts", "cell", "step", "latency", "omp", "batch", "rtf", "der", "ram_peak_mb", "mode"):
            assert field in r
        assert r["mode"] == "dry-run"
        assert r["rtf"] is None            # dry-run never invents an RTF
    # the 1.0-4-1 cell's knobs are carried into the record from the env file
    by = {r["cell"]: r for r in recs}
    assert by["test-diart-1.0-4-1"]["step"] == 1.0
    assert by["test-diart-1.0-4-1"]["omp"] == 4
    assert by["test-diart-0.5-2-1"]["omp"] == 2

    # resume: re-running the same cells appends nothing (idempotent)
    rc2 = sweep_diart.main(["--dry-run", "--log", log, "--cells", *cells])
    assert rc2 == 0
    with open(log) as fh:
        body2 = [ln for ln in fh if ln.strip() and not ln.startswith("#")]
    assert len(body2) == 2                 # still 2 — both skipped

    # --force re-runs them → 2 more lines
    sweep_diart.main(["--dry-run", "--log", log, "--cells", *cells, "--force"])
    with open(log) as fh:
        body3 = [ln for ln in fh if ln.strip() and not ln.startswith("#")]
    assert len(body3) == 4


def test_logged_cells_ignores_header_and_bad_lines(tmp_path):
    log = tmp_path / "x.log"
    log.write_text('# header comment\n{"cell": "a"}\ngarbage-not-json\n{"cell": "b"}\n')
    assert sweep_diart.logged_cells(str(log)) == {"a", "b"}


def test_fixtures_present_detects_wavs(tmp_path):
    # empty / missing dir → False (RTF-only image); a dir with a .wav → True (DER can run)
    assert sweep_diart.fixtures_present(str(tmp_path / "nope")) is False
    (tmp_path / "empty").mkdir()
    assert sweep_diart.fixtures_present(str(tmp_path / "empty")) is False
    (tmp_path / "empty" / "spkA_1.wav").write_bytes(b"RIFF")
    assert sweep_diart.fixtures_present(str(tmp_path / "empty")) is True
    # the in-repo fixtures ARE present (this checkout has them)
    assert sweep_diart.fixtures_present() is True


def test_grid_cells_discovers_the_grid():
    cells = sweep_diart.grid_cells()
    assert "test-diart-0.5-2-1" in cells
    assert "test-diart-1.0-4-1" in cells
    assert all(c.startswith("test-diart-") for c in cells)
