#!/usr/bin/env python3
"""DIART-SWEEP runner — the diart-on-CPU analog of the DiariZen box eval harness.

Iterates the DIART-SWEEP grid cells (``policies/test-diart-*.env``), runs the OFFLINE ``bench_rtf``
per cell under the cell's env (OMP threads + step/latency), and appends one JSON line per cell to an
append-only log (``task-plan/p0-diarization/diart-sweep.log``). This is a *measuring instrument*, not
a fix: it records the whole grid so the data — not us — picks the RTF<1-with-headroom winner.

  RTF (cumulative), rtf_p95, rtf_max  ← bench_rtf (the fixed, seeded, comparable synthetic clip)
  ram_peak_mb                         ← bench_rtf peak-RSS self-report (the 8 GB CVM must not OOM)
  der  (only with --with-der)         ← eval_diart on the labeled fixture clip ("holds DER" gate)

MUST run on the 4-vCPU test-Conclave CVM: Mac RTF is ~5x off from real, so laptop numbers LIE
(DIART-RTF-FIX-PLAN §1,§6). Run OFFLINE, one-shot, SEPARATE from the live WS path so a
CPU-saturating sweep never pollutes the live ``metric_samples`` the dashboard reads. And only in a
CLEAN idle window — RTF is CPU-sensitive; a noisy neighbor invalidates the cell.

Idempotent + resumable: a cell already in the log is skipped (``--force`` to re-run).

Usage (real, on the CVM — inside the diart container/venv, models cached):
    python tools/sweep_diart.py --seconds 60 --with-der --log /path/to/diart-sweep.log
    python tools/sweep_diart.py --cells test-diart-1.0-4-1 test-diart-0.5-2-1
Dry run (laptop / CI — no models; exercises parse + log + resume only):
    python tools/sweep_diart.py --dry-run --cells test-diart-0.5-2-1 test-diart-1.0-4-1
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import socket
import subprocess
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))          # services/diarization/tools
SERVICE_ROOT = os.path.dirname(_HERE)                         # services/diarization
POLICIES_DIR = os.path.join(SERVICE_ROOT, "policies")
BENCH = os.path.join(SERVICE_ROOT, "bench_rtf.py")
EVAL_DIART = os.path.join(_HERE, "eval_diart.py")
FIXTURES_DIR = os.path.join(SERVICE_ROOT, "tests", "fixtures", "speakers")


def fixtures_present(fixtures_dir: str = FIXTURES_DIR) -> bool:
    """Whether the labeled DER fixture clips are available (they may be omitted from an RTF-only
    image build). RTF never needs them; the DER gate does."""
    return os.path.isdir(fixtures_dir) and any(
        f.endswith(".wav") for f in os.listdir(fixtures_dir)
    )


# ── pure parsers (unit-testable without a real diart run) ────────────────────────────────

def parse_cell_env(path: str) -> dict:
    """Read a `KEY=VALUE` policy cell into a dict (ignores comments/blanks). Real env still wins at
    run time — this is only to pull the cell's step/latency/omp/batch for the record + child env."""
    out: dict[str, str] = {}
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def parse_bench_output(text: str) -> dict:
    """Extract RTF + per-step percentiles + peak RSS from a bench_rtf RESULT block, and derive the
    per-step RTF percentiles (p95_ms / budget_ms). Missing fields → None (a partial/failed run is
    still logged, not silently dropped)."""
    def _f(pat: str):
        m = re.search(pat, text)
        return float(m.group(1)) if m else None

    rtf = _f(r"RTF \(cumulative\):\s*([\d.]+)")
    p50 = _f(r"per-step ms\s*:\s*p50=([\d.]+)")
    p95 = _f(r"per-step ms\s*:\s*p50=[\d.]+\s+p95=([\d.]+)")
    mx = _f(r"per-step ms\s*:\s*p50=[\d.]+\s+p95=[\d.]+\s+max=([\d.]+)")
    budget = _f(r"budget/step\s*:\s*([\d.]+)\s*ms")
    ram = _f(r"peak rss\s*:\s*(-?[\d.]+)\s*MB")

    def _ratio(ms):
        return round(ms / budget, 3) if (ms is not None and budget) else None

    return {
        "rtf": rtf,
        "rtf_p95": _ratio(p95),
        "rtf_max": _ratio(mx),
        "p50_ms": p50, "p95_ms": p95, "max_ms": mx, "budget_ms": budget,
        "ram_peak_mb": int(ram) if ram is not None else None,
    }


def parse_eval_output(text: str) -> dict:
    """Pull DER (+ peak RSS if present) from an eval_diart `RESULT {json}` line."""
    m = re.search(r"RESULT\s+(\{.*\})", text)
    if not m:
        return {"der": None}
    try:
        rec = json.loads(m.group(1))
    except json.JSONDecodeError:
        return {"der": None}
    return {"der": rec.get("DER"), "eval_ram_peak_mb": rec.get("peak_rss_mb")}


def logged_cells(log_path: str) -> set[str]:
    """Cells already recorded in the log (for resume/idempotency). Comments/blanks skipped."""
    seen: set[str] = set()
    if not os.path.exists(log_path):
        return seen
    with open(log_path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                seen.add(json.loads(line)["cell"])
            except (json.JSONDecodeError, KeyError):
                continue
    return seen


# ── run one cell ─────────────────────────────────────────────────────────────────────────

def _child_env(cell_vals: dict) -> dict:
    env = dict(os.environ)
    env.update(cell_vals)
    return env


def run_cell(cell: str, seconds: float, with_der: bool, dry_run: bool, python: str) -> dict:
    """Run bench_rtf (+ optional eval_diart) for one cell and build its log record."""
    cell_path = os.path.join(POLICIES_DIR, f"{cell}.env")
    vals = parse_cell_env(cell_path)
    step = vals.get("CAPTURE_DIART_STEP", "0.5")
    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "cell": cell,
        "step": _num(step),
        "latency": _num(vals.get("CAPTURE_DIART_LATENCY", step)),
        "omp": _num(vals.get("OMP_NUM_THREADS", "?")),
        "batch": _num(vals.get("CAPTURE_DIARIZEN_BATCH", "1")),
        "seconds": seconds,
        "host": socket.gethostname(),
        "mode": "dry-run" if dry_run else "bench",
    }

    if dry_run:
        # Exercise the parse+log+resume path with NO models: sentinel metrics, real record shape.
        rec.update({"rtf": None, "rtf_p95": None, "rtf_max": None, "der": None, "ram_peak_mb": None})
        return rec

    env = _child_env(vals)
    proc = subprocess.run(
        [python, BENCH, str(seconds), str(step)],
        cwd=SERVICE_ROOT, env=env, capture_output=True, text=True,
    )
    parsed = parse_bench_output(proc.stdout)
    rec.update({k: parsed.get(k) for k in ("rtf", "rtf_p95", "rtf_max", "ram_peak_mb")})
    rec["der"] = None
    if proc.returncode != 0:
        rec["error"] = (proc.stderr or "").strip()[-500:]

    if with_der:
        if not fixtures_present():
            # RTF (seeded synthetic clip) is the primary metric and always works; the DER gate needs a
            # labeled fixture that may not be baked into the image (RTF-only build). Degrade cleanly —
            # keep the RTF grid, don't fail the run (coordinator instruction).
            rec["der"] = None
            rec["der_note"] = "unavailable (no fixture in image)"
        else:
            # Inherit the container's CAPTURE_DIART_OFFLINE (do NOT force offline) so DER loads pyannote
            # the SAME way bench does — online with HF_TOKEN on the no-cache image, offline on a baked one.
            eval_env = _child_env({**vals, "CAPTURE_DIARIZER": "diart"})
            ev = subprocess.run(
                [python, EVAL_DIART], cwd=SERVICE_ROOT, env=eval_env, capture_output=True, text=True,
            )
            edata = parse_eval_output(ev.stdout)
            rec["der"] = edata.get("der")
            if rec.get("ram_peak_mb") in (None, -1) and edata.get("eval_ram_peak_mb") not in (None, -1):
                rec["ram_peak_mb"] = edata.get("eval_ram_peak_mb")
            if ev.returncode != 0 and "error" not in rec:
                rec["error"] = ("eval_diart: " + (ev.stderr or "").strip())[-500:]
    return rec


def _num(v: str):
    try:
        f = float(v)
        return int(f) if f.is_integer() else f
    except (TypeError, ValueError):
        return v


# ── log + orchestration ────────────────────────────────────────────────────────────────

_LOG_HEADER = (
    "# DIART-SWEEP log — CPU RTF<1 grid (append-only). One JSON line per cell.\n"
    "# Fields: ts cell step latency omp batch seconds rtf rtf_p95 rtf_max der ram_peak_mb host mode\n"
    "# rtf = cumulative (bench_rtf, seeded synthetic clip); rtf_p95/max = per-step ms / budget.\n"
    "# der = eval_diart on the labeled fixture ('holds DER' gate; only with --with-der).\n"
    "# VALID ONLY on the 4-vCPU test-Conclave CVM, offline, idle window. Mac numbers LIE.\n"
    "# Winner = lowest rtf WITH headroom (<= ~0.7) that HOLDS DER — then stage-on-win (gated).\n"
)


def append_record(log_path: str, rec: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    new = not os.path.exists(log_path) or os.path.getsize(log_path) == 0
    with open(log_path, "a") as fh:
        if new:
            fh.write(_LOG_HEADER)
        fh.write(json.dumps(rec) + "\n")


def default_log_path() -> str:
    """Walk up from the service root to find task-plan/p0-diarization/; fall back to CWD."""
    d = SERVICE_ROOT
    for _ in range(8):
        cand = os.path.join(d, "task-plan", "p0-diarization")
        if os.path.isdir(cand):
            return os.path.join(cand, "diart-sweep.log")
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return os.path.join(os.getcwd(), "diart-sweep.log")


def grid_cells() -> list[str]:
    return sorted(
        os.path.basename(p)[:-4]
        for p in glob.glob(os.path.join(POLICIES_DIR, "test-diart-*.env"))
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="DIART-SWEEP CPU RTF<1 grid runner")
    ap.add_argument("--cells", nargs="*", help="cell names (default: all grid cells)")
    ap.add_argument("--seconds", type=float, default=60.0, help="audio seconds per bench (default 60)")
    ap.add_argument("--with-der", action="store_true", help="also run eval_diart for the DER gate")
    ap.add_argument("--dry-run", action="store_true", help="no models — exercise parse/log/resume")
    ap.add_argument("--force", action="store_true", help="re-run cells already in the log")
    ap.add_argument("--log", default=None, help="log path (default: task-plan/p0-diarization/diart-sweep.log)")
    ap.add_argument("--python", default=sys.executable, help="interpreter for child bench/eval runs")
    args = ap.parse_args(argv)

    log_path = args.log or default_log_path()
    cells = args.cells or grid_cells()
    if not cells:
        print("no grid cells found", file=sys.stderr)
        return 1

    done = set() if args.force else logged_cells(log_path)
    ran = skipped = 0
    for cell in cells:
        if cell in done:
            print(f"[skip] {cell} (already logged)", flush=True)
            skipped += 1
            continue
        print(f"[run ] {cell} …", flush=True)
        rec = run_cell(cell, args.seconds, args.with_der, args.dry_run, args.python)
        append_record(log_path, rec)
        ran += 1
        print(f"       rtf={rec.get('rtf')} p95={rec.get('rtf_p95')} max={rec.get('rtf_max')} "
              f"der={rec.get('der')} ram={rec.get('ram_peak_mb')}MB", flush=True)

    print(f"\n[done] ran={ran} skipped={skipped} → {log_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
