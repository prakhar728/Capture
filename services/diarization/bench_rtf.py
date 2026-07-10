#!/usr/bin/env python3
"""#29 diart RTF benchmark — measure the streaming diarizer's real-time factor on THIS box.

RTF = wall-time / audio-duration. RTF < 1 = diart keeps up with realtime; RTF > 1 = the live audio
queue grows and captions fall progressively behind (the compounding lag). The C.2 spike measured
~0.28 on a fast box; this tells you what the 4-vCPU Phala CVM actually does.

The hot path: every `step` seconds, diart runs segmentation (pyannote/segmentation-3.0) + embedding
forward passes over its sliding ~5 s window, synchronously, on CPU. If that takes longer than `step`,
RTF > 1. This bench feeds `step`-sized frames and times each feed() = one diarization step.

Run LOCALLY (diart-native venv, from services/diarization/):
    python bench_rtf.py [seconds] [step]
Run on the CVM (NO redeploy — models are cached + HF_TOKEN is in the container env):
    docker cp bench_rtf.py capture-diart:/tmp/bench_rtf.py
    docker exec -e OMP_NUM_THREADS=4 capture-diart python /tmp/bench_rtf.py 60 0.5

Sweep the `step` lever (bigger step = fewer/larger forward passes = lower RTF, but the live
transcript lags by ~step seconds):
    ... python /tmp/bench_rtf.py 60 1.0
    ... python /tmp/bench_rtf.py 60 2.0
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

# Make `diarization.diart_engine` importable whether run from services/diarization/ or /tmp in-container.
_here = os.path.dirname(os.path.abspath(__file__))
for _p in (_here, os.path.dirname(_here), os.path.join(_here, "diarization")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
try:
    from diarization.diart_engine import DiartDiarizer
except ModuleNotFoundError:
    from diart_engine import DiartDiarizer  # type: ignore

SR = 16_000


def _speechish(seconds: float) -> np.ndarray:
    """Amplitude-modulated noise with ~5 s speaker turns — enough structure that segmentation +
    embedding do real work (pure silence under-counts). Seeded so runs are comparable."""
    rng = np.random.default_rng(0)
    n = int(seconds * SR)
    base = rng.standard_normal(n).astype(np.float32)
    t = np.arange(n)
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 4 * t / SR)          # ~4 Hz syllable envelope
    turn = 0.6 + 0.4 * np.sign(np.sin(2 * np.pi * t / SR / 5))  # a "turn" flip every ~5 s
    return (base * env * turn * 0.3).astype(np.float32)


def main() -> None:
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0
    step = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5

    try:
        import torch
        threads = torch.get_num_threads()
    except Exception:
        threads = "?"
    print(f"[bench] OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS','?')} torch_threads={threads} "
          f"step={step}s latency={step}s device=cpu", flush=True)

    d = DiartDiarizer(step=step, latency=step)
    d.start("bench")

    audio = _speechish(seconds)
    frame = int(step * SR)
    frames = [audio[i:i + frame] for i in range(0, len(audio), frame)
              if len(audio[i:i + frame]) == frame]

    # Warm-up: the first feed loads/JITs the models — exclude it from the RTF.
    t = time.perf_counter()
    d.feed(frames[0], SR)
    print(f"[bench] warm-up feed (model load): {(time.perf_counter()-t)*1000:.0f} ms", flush=True)

    per = []
    t0 = time.perf_counter()
    for f in frames[1:]:
        s = time.perf_counter()
        d.feed(f, SR)
        per.append(time.perf_counter() - s)
    wall = time.perf_counter() - t0

    audio_dur = len(per) * step
    per_ms = np.array(per) * 1000
    print("\n========== RESULT ==========")
    print(f"  audio processed : {audio_dur:.1f} s  ({len(per)} steps of {step}s)")
    print(f"  wall time       : {wall:.1f} s")
    print(f"  RTF (cumulative): {wall/audio_dur:.2f}   <-- >1.0 means it CAN'T keep up (lag grows)")
    print(f"  per-step ms     : p50={np.percentile(per_ms,50):.0f}  "
          f"p95={np.percentile(per_ms,95):.0f}  max={per_ms.max():.0f}")
    print(f"  budget/step     : {step*1000:.0f} ms  (each step must finish under this for RTF<1)")
    print("============================")


if __name__ == "__main__":
    main()
