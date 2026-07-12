#!/usr/bin/env python3
"""diart REAL-meeting DER eval — score the live diart engine on a real AMI meeting against the
``only_words`` RTTM gold, restricted to the meeting's ``.uem`` region, **collar 0, overlap scored**
(identical methodology to the DiariZen GPU-box eval — see OBSERVATIONS-track-A.md), so diart's live
number is comparable to the post-pass model's.

Unlike ``eval_diart.py`` (a ~24 s synthetic tiled clip — a sanity gate, not real accuracy), this feeds
a real 16 kHz mono meeting wav and scores against real RTTM turns. Supports ``--max-seconds`` so the
duration sweep gets a DER *per truncation* (5/10/15/full min) that is apples-to-apples: the reference
and the scored region are clipped to the same window as the audio.

Run (DIART venv, from services/diarization/):
    HF_TOKEN=hf_... CAPTURE_DIART_OFFLINE=0 CAPTURE_DIART_STEP=1.0 CAPTURE_DIART_LATENCY=1.0 \
      .venv-diart/bin/python tools/eval_diart_real.py \
        --wav ../../FPM/eval_data/ES2004a.16k.wav \
        --rttm ../../FPM/eval_data/AMI-diarization-setup/only_words/rttms/test/ES2004a.rttm \
        --uem ../../FPM/eval_data/AMI-diarization-setup/uems/test/ES2004a.uem [--max-seconds 300]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
SERVICE_ROOT = os.path.dirname(_HERE)
for _p in (SERVICE_ROOT, os.path.join(SERVICE_ROOT, "diarization")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from diarization import config          # noqa: E402
from diarization.diart_engine import DiartDiarizer   # noqa: E402

SR = 16_000


# ── pure gold parsers (unit-testable without diart / pyannote-run) ───────────────────────────

def parse_rttm(path: str) -> list[tuple[float, float, str]]:
    """NIST RTTM → list of (start, end, speaker). Only ``SPEAKER`` rows; fields are
    ``SPEAKER <uri> <chan> <start> <dur> <NA> <NA> <spk> <NA> <NA>`` → end = start + dur. Blank/
    comment/short rows skipped. Durations <= 0 dropped (defensive)."""
    out: list[tuple[float, float, str]] = []
    with open(path) as fh:
        for line in fh:
            f = line.split()
            if len(f) < 8 or f[0] != "SPEAKER":
                continue
            start, dur, spk = float(f[3]), float(f[4]), f[7]
            if dur <= 0:
                continue
            out.append((start, start + dur, spk))
    return out


def parse_uem(path: str) -> list[tuple[float, float]]:
    """UEM → list of (start, end) scored regions. Rows are ``<uri> <chan> <tstart> <tend>``.
    Blank/short rows skipped."""
    out: list[tuple[float, float]] = []
    with open(path) as fh:
        for line in fh:
            f = line.split()
            if len(f) < 4:
                continue
            try:
                start, end = float(f[2]), float(f[3])
            except ValueError:
                continue
            if end > start:
                out.append((start, end))
    return out


def clip_regions(regions: list[tuple[float, float]], max_seconds: float | None) -> list[tuple[float, float]]:
    """Intersect each (start,end) with [0, max_seconds] for a truncated sweep point (None/<=0 →
    unchanged). Drops regions fully past the cut; clips a straddling one. Pure → unit-testable.
    This is what keeps DER-per-duration apples-to-apples: audio, reference (via uem) and scored
    region are all clipped to the same window."""
    if max_seconds is None or max_seconds <= 0:
        return list(regions)
    out = []
    for s, e in regions:
        e2 = min(e, max_seconds)
        if e2 > s:
            out.append((s, e2))
    return out


# ── pyannote annotation builders (thin; the parsers above hold the real logic) ───────────────

def _annotation(turns):
    from pyannote.core import Annotation, Segment
    a = Annotation()
    for i, (s, e, lab) in enumerate(turns):
        a[Segment(s, e), i] = lab
    return a


def _timeline(regions):
    from pyannote.core import Segment, Timeline
    return Timeline([Segment(s, e) for s, e in regions])


def _run_diart(audio: np.ndarray, step: float, latency: float, offline: bool):
    d = DiartDiarizer(step=step, latency=latency, offline=offline)
    d.start("eval-real")
    frame = int(step * SR)
    segs = []
    t0 = time.monotonic()
    for i in range(0, len(audio), frame):
        segs += list(d.feed(audio[i:i + frame], SR))
    segs += list(d.finish())
    return segs, time.monotonic() - t0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="diart real-meeting DER (AMI, collar 0, overlap, uem)")
    ap.add_argument("--wav", required=True)
    ap.add_argument("--rttm", required=True)
    ap.add_argument("--uem", required=True)
    ap.add_argument("--max-seconds", type=float, default=None)
    args = ap.parse_args(argv)

    import soundfile as sf
    from pyannote.metrics.diarization import DiarizationErrorRate

    audio, sr = sf.read(args.wav, dtype="float32", always_2d=False)
    if audio.ndim > 1 or sr != SR:
        print(f"ERROR {args.wav}: need 16k mono, got sr={sr} ndim={audio.ndim}", file=sys.stderr)
        return 2
    if args.max_seconds:
        audio = audio[: int(args.max_seconds * SR)]

    ref = _annotation(parse_rttm(args.rttm))
    uem = _timeline(clip_regions(parse_uem(args.uem), args.max_seconds))

    step, latency = config.DIART_STEP, config.DIART_LATENCY
    offline = os.environ.get("CAPTURE_DIART_OFFLINE", "0") == "1"
    segs, elapsed = _run_diart(audio, step, latency, offline)
    hyp = _annotation([(s.start, s.end, s.local_speaker) for s in segs])

    metric = DiarizationErrorRate()            # collar 0, overlap scored (pyannote defaults)
    der = float(metric(ref, hyp, uem=uem))
    dur = len(audio) / SR
    rec = {
        "engine": "diart", "wav": os.path.basename(args.wav),
        "step_sec": step, "latency_sec": latency, "offline": offline,
        "max_seconds": args.max_seconds, "dur_sec": round(dur, 1),
        "segments": len(segs),
        "hyp_speakers": sorted({s.local_speaker for s in segs}),
        "ref_speakers": sorted(ref.labels()),
        "DER": round(der, 4),
        "elapsed_sec": round(elapsed, 1), "rtf": round(elapsed / dur, 3) if dur else None,
    }
    print("RESULT", json.dumps(rec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
