#!/usr/bin/env python3
"""DIART-DURATION-SWEEP runner — real-meeting eval of diart across increasing DURATIONS.

For each (config × duration) cell it runs, EACH IN A FRESH PROCESS (Track A method → clean peak RSS):
  • ``bench_rtf --wav <meeting> --max-seconds <dur>``  → RTF, RTF-trend slope, RSS-over-time slope + peak
  • ``eval_diart_real --wav … --rttm … --uem … --max-seconds <dur>`` → DER (collar 0, overlap, uem)
and appends one JSON line per cell to an append-only log. Purpose (see DIART-DURATION-SWEEP.md): find
whether diart's OWN RAM grows with meeting length (rss_slope) or stays flat (→ the linear live-RAM is the
service full-audio buffer, not diart), while also getting real-meeting RTF + DER per duration.

MUST run on the 4-vCPU CVM for valid RTF/RAM (Mac magnitudes LIE; DER is platform-independent). Configs
default to the sweep winner (step 1.0 / OMP 4) + the prod baseline (step 0.5 / OMP 2). Idempotent +
resumable (a logged cell is skipped; ``--force`` re-runs).

Run (on the CVM image, AMI baked at /app/tests/fixtures/ami/):
    python tools/sweep_diart_duration.py --wav tests/fixtures/ami/ES2004a.16k.wav \
        --rttm tests/fixtures/ami/ES2004a.rttm --uem tests/fixtures/ami/ES2004a.uem \
        --durations 300 600 900 0 --log /app/diart-duration.log
Dry run (laptop/CI — no diart; exercises parse/log/resume):
    python tools/sweep_diart_duration.py --wav x --rttm y --uem z --durations 300 0 --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
SERVICE_ROOT = os.path.dirname(_HERE)
BENCH = os.path.join(SERVICE_ROOT, "bench_rtf.py")
EVAL_REAL = os.path.join(_HERE, "eval_diart_real.py")

# config name → (step, latency, omp). Winner + prod baseline; extend via --config.
CONFIGS = {
    "winner-1.0-4": {"step": "1.0", "latency": "1.0", "omp": "4"},
    "baseline-0.5-2": {"step": "0.5", "latency": "0.5", "omp": "2"},
}


# ── pure parsers (unit-testable without a diart run) ─────────────────────────────────────────

def parse_bench(text: str) -> dict:
    """Pull RTF + RSS-growth + RTF-trend from a bench_rtf RESULT/RSS/TREND block. Missing → None."""
    def _f(pat):
        m = re.search(pat, text)
        return float(m.group(1)) if m else None
    return {
        "rtf": _f(r"RTF \(cumulative\):\s*([\d.]+)"),
        "rss_peak_mb": (lambda v: int(v) if v is not None else None)(_f(r"peak rss\s*:\s*(-?[\d.]+)\s*MB")),
        "rss_slope_mb_per_min": _f(r"growth slope\s*:\s*(-?[\d.]+)\s*MB per min"),
        "rtf_slope_ms_per_60s": _f(r"slope\s*:\s*-?[\d.]+\s*ms/step\s*\((-?[\d.]+)\s*ms per 60"),
    }


def parse_der(text: str) -> dict:
    """Pull DER (+ speaker counts) from an eval_diart_real ``RESULT {json}`` line. Missing → None."""
    m = re.search(r"RESULT\s+(\{.*\})", text)
    if not m:
        return {"der": None}
    try:
        rec = json.loads(m.group(1))
    except json.JSONDecodeError:
        return {"der": None}
    return {"der": rec.get("DER"),
            "hyp_speakers": len(rec.get("hyp_speakers", []) or []),
            "ref_speakers": len(rec.get("ref_speakers", []) or [])}


def dur_label(seconds) -> str:
    """0/None = full meeting; else whole minutes if clean, else seconds."""
    if not seconds:
        return "full"
    s = float(seconds)
    return f"{int(s/60)}min" if s % 60 == 0 else f"{int(s)}s"


def logged_cells(log_path: str) -> set[str]:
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


# ── run one cell ─────────────────────────────────────────────────────────────────────────────

def _child_env(cfg: dict) -> dict:
    env = dict(os.environ)
    env.update({
        "CAPTURE_DIART_STEP": cfg["step"], "CAPTURE_DIART_LATENCY": cfg["latency"],
        "OMP_NUM_THREADS": cfg["omp"], "MKL_NUM_THREADS": cfg["omp"],
        "CAPTURE_DIARIZER": "diart",
    })
    return env


def run_cell(cfg_name, cfg, seconds, wav, rttm, uem, with_der, dry_run, python) -> dict:
    ms = str(int(seconds)) if seconds else "0"
    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "cell": f"{cfg_name}@{dur_label(seconds)}",
        "config": cfg_name, "step": float(cfg["step"]), "omp": int(cfg["omp"]),
        "dur": dur_label(seconds), "max_seconds": (int(seconds) if seconds else 0),
        "host": socket.gethostname(), "mode": "dry-run" if dry_run else "bench",
    }
    if dry_run:
        rec.update({"rtf": None, "rss_peak_mb": None, "rss_slope_mb_per_min": None,
                    "rtf_slope_ms_per_60s": None, "der": None})
        return rec

    env = _child_env(cfg)
    b = subprocess.run([python, BENCH, "--wav", wav, "--max-seconds", ms, "9999", cfg["step"]],
                       cwd=SERVICE_ROOT, env=env, capture_output=True, text=True)
    rec.update(parse_bench(b.stdout))
    rec["der"] = None
    if b.returncode != 0:
        rec["error"] = (b.stderr or "").strip()[-400:]

    if with_der:
        e = subprocess.run([python, EVAL_REAL, "--wav", wav, "--rttm", rttm, "--uem", uem,
                            "--max-seconds", ms], cwd=SERVICE_ROOT, env=env,
                           capture_output=True, text=True)
        rec.update(parse_der(e.stdout))
        if e.returncode != 0 and "error" not in rec:
            rec["error"] = ("eval_diart_real: " + (e.stderr or "").strip())[-400:]
    return rec


# ── log + orchestration ────────────────────────────────────────────────────────────────────

_LOG_HEADER = (
    "# DIART-DURATION-SWEEP log — real AMI, diart across durations (append-only, one JSON line/cell).\n"
    "# Fields: ts cell config step omp dur max_seconds rtf rss_peak_mb rss_slope_mb_per_min\n"
    "#         rtf_slope_ms_per_60s der host mode.\n"
    "# rss_slope_mb_per_min = diart's OWN RAM growth rate (bench never buffers the recording).\n"
    "#   ~0 = diart bounded (linear live-RAM is the service full-audio buffer); >0 = diart grows.\n"
    "# der = eval_diart_real (AMI only_words RTTM, collar 0, overlap, uem-restricted).\n"
    "# VALID RTF/RAM ONLY on the 4-vCPU CVM. Mac magnitudes LIE (DER is platform-independent).\n"
)


def append_record(log_path: str, rec: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    new = not os.path.exists(log_path) or os.path.getsize(log_path) == 0
    with open(log_path, "a") as fh:
        if new:
            fh.write(_LOG_HEADER)
        fh.write(json.dumps(rec) + "\n")


def default_log_path() -> str:
    d = SERVICE_ROOT
    for _ in range(8):
        cand = os.path.join(d, "task-plan", "p0-diarization")
        if os.path.isdir(cand):
            return os.path.join(cand, "diart-duration.log")
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return os.path.join(os.getcwd(), "diart-duration.log")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="DIART-DURATION-SWEEP runner (real AMI)")
    ap.add_argument("--wav", required=True)
    ap.add_argument("--rttm", required=True)
    ap.add_argument("--uem", required=True)
    ap.add_argument("--durations", nargs="+", type=int, default=[300, 600, 900, 0],
                    help="seconds per truncation; 0 = full meeting")
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS), help=f"subset of {list(CONFIGS)}")
    ap.add_argument("--no-der", action="store_true", help="skip DER (RTF/RAM only)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--log", default=None)
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args(argv)

    log_path = args.log or default_log_path()
    done = set() if args.force else logged_cells(log_path)
    ran = skipped = 0
    for cfg_name in args.configs:
        cfg = CONFIGS[cfg_name]
        for seconds in args.durations:
            cell = f"{cfg_name}@{dur_label(seconds)}"
            if cell in done:
                print(f"[skip] {cell}", flush=True); skipped += 1; continue
            print(f"[run ] {cell} …", flush=True)
            rec = run_cell(cfg_name, cfg, seconds, args.wav, args.rttm, args.uem,
                           not args.no_der, args.dry_run, args.python)
            append_record(log_path, rec)
            ran += 1
            print(f"       rtf={rec.get('rtf')} rss_peak={rec.get('rss_peak_mb')}MB "
                  f"rss_slope={rec.get('rss_slope_mb_per_min')}MB/min der={rec.get('der')}", flush=True)
    print(f"\n[done] ran={ran} skipped={skipped} → {log_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
