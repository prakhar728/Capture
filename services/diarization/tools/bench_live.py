#!/usr/bin/env python3
"""Instrumented diart RTF bench — live per-chunk heartbeat + auto-abort over an RTF threshold.

Unlike ``bench_rtf.py`` (silent until the whole clip finishes), this streams structured, greppable
``@@``-markers with wall-clock timestamps so an external monitor reads MACHINE output, not raw logs,
and can cut a doomed config the instant it crosses the real-time threshold:

  @@START  cfg=<label> ts=HH:MM:SS step=.. chunks=N omp=.. int8=0|1 ort_intra=.. abort_rtf=..
  @@LOADED cfg=<label> model_load=<s>s ts=..        (isolates model-load time from bench time)
  @@TICK   cfg=<label> k=<k>/<N> rtf=<cum> el=<s>s   (heartbeat every --tick chunks)
  @@ABORT  cfg=<label> k=.. rtf=<cum> reason=over_threshold_<thr> ts=..   (RTF crossed the bar)
  @@DONE   cfg=<label> rtf=<cum> wall=<s>s dur=<s>s p50=..ms p95=..ms max=..ms ts=..

Respects the same env the engine reads (CAPTURE_DIART_EMBED_INT8, CAPTURE_DIART_ONNX_INTRA_THREADS,
OMP_NUM_THREADS). Run from services/diarization/:
    OMP_NUM_THREADS=4 CAPTURE_DIART_EMBED_INT8=/app/artifacts/..int8-static.onnx \
      python tools/bench_live.py --wav tests/fixtures/ami/ES2004a.16k.wav --max-seconds 30 --step 1.0 \
        --label int8-omp4 --abort-rtf 1.15
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
SERVICE_ROOT = os.path.dirname(_HERE)
for _p in (SERVICE_ROOT, os.path.join(SERVICE_ROOT, "diarization")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from diarization.diart_engine import DiartDiarizer  # noqa: E402

SR = 16_000


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="instrumented diart RTF bench (live + auto-abort)")
    ap.add_argument("--wav", required=True)
    ap.add_argument("--max-seconds", type=float, default=30.0)
    ap.add_argument("--step", type=float, default=1.0)
    ap.add_argument("--label", default="run")
    ap.add_argument("--abort-rtf", type=float, default=1.15, help="abort once STEADY-STATE RTF exceeds this")
    ap.add_argument("--warmup-discard", type=int, default=10, help="feed but DON'T time the first N chunks (cold caches/paging after model load make them non-representative); RTF is measured on the rest")
    ap.add_argument("--tick", type=int, default=5, help="emit a @@TICK every N measured chunks")
    a = ap.parse_args(argv)

    import soundfile as sf

    audio, sr = sf.read(a.wav, dtype="float32", always_2d=False)
    if sr != SR or audio.ndim > 1:
        print(f"@@ERROR cfg={a.label} msg=need_16k_mono got_sr={sr} ndim={audio.ndim}", flush=True)
        return 2
    audio = audio[: int(a.max_seconds * SR)]
    frame = int(a.step * SR)
    frames = [audio[i:i + frame] for i in range(0, len(audio), frame) if len(audio[i:i + frame]) == frame]

    int8 = os.environ.get("CAPTURE_DIART_EMBED_INT8", "")
    ort = os.environ.get("CAPTURE_DIART_ONNX_INTRA_THREADS", "")
    omp = os.environ.get("OMP_NUM_THREADS", "?")
    print(f"@@START cfg={a.label} ts={time.strftime('%H:%M:%S')} step={a.step} chunks={len(frames)} "
          f"omp={omp} int8={'1' if int8 else '0'} ort_intra={ort or '-'} abort_rtf={a.abort_rtf}", flush=True)

    d = DiartDiarizer(step=a.step, latency=a.step)
    t = time.perf_counter()
    d.start("bench")                                  # builds pipeline = model load (the earlier "stuck" suspect)
    print(f"@@LOADED cfg={a.label} model_load={time.perf_counter()-t:.1f}s ts={time.strftime('%H:%M:%S')}", flush=True)

    # WARM-UP: feed the first N chunks WITHOUT timing them. After a fresh (58s online) model load the
    # first chunks pay cold caches / memory paging / lazy MKL init — timing them inflates RTF 5-6x and
    # is NOT the steady-state a live meeting sees. We report RTF on the chunks AFTER warm-up only.
    warm = min(a.warmup_discard, max(0, len(frames) - 2))
    for f in frames[:warm]:
        d.feed(f, SR)
    print(f"@@WARM cfg={a.label} discarded={warm} chunks ts={time.strftime('%H:%M:%S')}", flush=True)

    per: list[float] = []
    measured = frames[warm:]
    for k, f in enumerate(measured, start=1):
        s = time.perf_counter()
        d.feed(f, SR)
        per.append(time.perf_counter() - s)
        cum = sum(per)
        rtf = cum / (k * a.step)                       # steady-state RTF (warm-up excluded)
        if k % a.tick == 0:
            print(f"@@TICK cfg={a.label} k={k}/{len(measured)} rtf={rtf:.2f} el={cum:.1f}s", flush=True)
        if k >= 5 and rtf > a.abort_rtf:               # abort on STEADY-STATE (a few measured chunks in)
            print(f"@@ABORT cfg={a.label} k={k}/{len(measured)} rtf={rtf:.2f} "
                  f"reason=over_threshold_{a.abort_rtf} ts={time.strftime('%H:%M:%S')}", flush=True)
            return 0
    wall = sum(per)
    dur = len(per) * a.step
    pm = np.array(per) * 1000
    print(f"@@DONE cfg={a.label} rtf={wall/dur:.2f} wall={wall:.1f}s measured={len(per)}chunks "
          f"p50={np.percentile(pm,50):.0f}ms p95={np.percentile(pm,95):.0f}ms max={pm.max():.0f}ms "
          f"ts={time.strftime('%H:%M:%S')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
