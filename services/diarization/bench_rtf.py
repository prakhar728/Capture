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

H1-vs-H2 diagnostic: the RESULT block now also reports the per-step-ms TREND over the run —
mean ms per decile + a linear-fit slope (ms per 60 s of audio). A rising slope = H2 (diart state
grows over the meeting); a flat slope = H1 (per-step cost is constant; any lag is pure audio_q
compounding). Dump the raw per-step series with `--csv`:
    python bench_rtf.py 60 0.5 --csv /tmp/bench.csv     # writes step_index,elapsed_sec,ms rows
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


def _rss_to_mb(raw: int) -> int:
    """Normalize a `resource.getrusage(...).ru_maxrss` value to MB. Linux reports KB, macOS/BSD
    report bytes — pure so the platform math is unit-testable without a real diart run."""
    if raw <= 0:
        return -1
    divisor = 1024 if sys.platform == "darwin" else 1  # macOS: bytes→KB, then KB→MB below
    kb = raw / divisor
    return int(kb / 1024)


def peak_rss_mb() -> int:
    """This process's peak resident set size in MB (the diart cell's memory high-water mark).
    Feeds the DIART-SWEEP log's `ram_peak` field — the 8 GB CVM must not OOM (deploy-guide G18)."""
    try:
        import resource
        return _rss_to_mb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:  # noqa: BLE001 — memory reporting must never fail the bench
        return -1


def cur_rss_mb() -> int:
    """This process's CURRENT resident set size in MB — for the RAM-over-time curve (distinct from
    ``peak_rss_mb``, which only ever rises). Linux: ``/proc/self/status`` ``VmRSS`` (true current, so
    the curve can go flat/down — what tells diart-bounded from diart-growing). macOS has no /proc →
    fall back to ``peak_rss_mb`` (peak is monotonic, so the Mac curve is a growth *envelope* only;
    the authoritative curve is the Linux CVM run). -1 if unavailable."""
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024   # KB → MB
    except OSError:
        pass
    return peak_rss_mb()


def rss_slope(samples) -> dict:
    """Pure RAM-growth math over an ``(audio_sec, rss_mb)`` sample series (no diart needed →
    unit-testable). Linear-fits rss vs audio-seconds and reports the slope as **MB per minute of
    audio** — the diart-RAM-vs-duration growth rate — plus first/last/peak. Samples with a -1
    sentinel are dropped; <2 valid points → 0.0 slope (not an error).

    Returns {"n", "first_mb", "last_mb", "peak_mb", "slope_mb_per_min"}."""
    pts = [(float(a), float(r)) for a, r in samples if r is not None and r >= 0]
    n = len(pts)
    peak = int(max((r for _, r in pts), default=-1))
    if n < 2:
        return {"n": n,
                "first_mb": int(pts[0][1]) if pts else -1,
                "last_mb": int(pts[-1][1]) if pts else -1,
                "peak_mb": peak, "slope_mb_per_min": 0.0}
    xs = np.array([p[0] for p in pts], dtype=float)
    ys = np.array([p[1] for p in pts], dtype=float)
    slope_per_sec = float(np.polyfit(xs, ys, 1)[0])
    return {"n": n, "first_mb": int(pts[0][1]), "last_mb": int(pts[-1][1]),
            "peak_mb": peak, "slope_mb_per_min": slope_per_sec * 60.0}


def trend(per_ms, step: float) -> dict:
    """Pure H1-vs-H2 trend math over the per-step diarize-ms series (no diart needed → unit-testable).

    Splits `per_ms` into 10 index-ordered deciles (mean ms each) and linear-fits ms-vs-step-index,
    reporting the slope both per-step and normalized to **ms per 60 s of audio** (a step is `step`
    seconds of audio, so 60 s = 60/step steps). A positive slope = per-step cost RISES over the run
    (H2: diart state growth); ~0 = flat (H1: pure audio_q compounding).

    Returns {"n", "deciles": [mean_ms,...], "slope_ms_per_step", "slope_ms_per_60s"}. Degenerate
    inputs (<2 points) yield a 0.0 slope rather than raising.
    """
    arr = np.asarray(per_ms, dtype=float)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "deciles": [], "slope_ms_per_step": 0.0, "slope_ms_per_60s": 0.0}
    deciles = [float(b.mean()) for b in np.array_split(arr, min(10, n)) if b.size]
    if n < 2:
        return {"n": n, "deciles": deciles, "slope_ms_per_step": 0.0, "slope_ms_per_60s": 0.0}
    idx = np.arange(n, dtype=float)
    slope_per_step = float(np.polyfit(idx, arr, 1)[0])
    slope_per_60s = slope_per_step * (60.0 / step) if step > 0 else slope_per_step
    return {"n": n, "deciles": deciles,
            "slope_ms_per_step": slope_per_step, "slope_ms_per_60s": slope_per_60s}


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


def load_wav(path: str, max_seconds: float | None = None) -> np.ndarray:
    """Load a real 16 kHz mono wav as float32 for the duration sweep (feeds diart the SAME way as
    the synthetic clip). Enforces 16 kHz mono (the diart image pins 16k mono — a mismatch would make
    RTF/DER meaningless, so fail loud). ``max_seconds`` truncates for the 5/10/15-min sweep points.
    Pure I/O — the truncation math is the unit-testable part."""
    import soundfile as sf
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        raise ValueError(f"{path}: expected mono, got {audio.ndim}-ch (diart runs 16k mono)")
    if sr != SR:
        raise ValueError(f"{path}: expected {SR} Hz, got {sr} Hz (resample to 16k first)")
    return truncate_audio(audio, max_seconds)


def truncate_audio(audio: np.ndarray, max_seconds: float | None) -> np.ndarray:
    """Truncate a 16 kHz signal to ``max_seconds`` (None/<=0 → unchanged). Pure → unit-testable."""
    if max_seconds is None or max_seconds <= 0:
        return audio
    return audio[: int(max_seconds * SR)]


def main() -> None:
    argv = list(sys.argv[1:])

    def _take(flag: str):
        if flag in argv:
            i = argv.index(flag)
            val = argv[i + 1] if i + 1 < len(argv) else None
            del argv[i:i + 2]
            return val
        return None

    csv_path = _take("--csv")
    wav_path = _take("--wav")                 # real-audio input (else the seeded synthetic clip)
    max_seconds = _take("--max-seconds")      # truncate real audio (the 5/10/15-min sweep points)
    seconds = float(argv[0]) if len(argv) > 0 else 60.0
    step = float(argv[1]) if len(argv) > 1 else 0.5

    try:
        import torch
        threads = torch.get_num_threads()
    except Exception:
        threads = "?"
    print(f"[bench] OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS','?')} torch_threads={threads} "
          f"step={step}s latency={step}s device=cpu", flush=True)

    d = DiartDiarizer(step=step, latency=step)
    d.start("bench")

    if wav_path:
        audio = load_wav(wav_path, float(max_seconds) if max_seconds else None)
        print(f"[bench] real audio: {wav_path}  {len(audio)/SR:.1f}s"
              f"{f' (truncated to {max_seconds}s)' if max_seconds else ''}", flush=True)
    else:
        audio = _speechish(seconds)
    frame = int(step * SR)
    frames = [audio[i:i + frame] for i in range(0, len(audio), frame)
              if len(audio[i:i + frame]) == frame]

    # Warm-up: the first feed loads/JITs the models — exclude it from the RTF.
    t = time.perf_counter()
    d.feed(frames[0], SR)
    print(f"[bench] warm-up feed (model load): {(time.perf_counter()-t)*1000:.0f} ms", flush=True)

    per = []
    rss_samples = [(0.0, cur_rss_mb())]                 # post-warmup baseline
    rss_every = max(1, int(round(5.0 / step)))          # sample RSS ~ every 5 s of audio
    t0 = time.perf_counter()
    for k, f in enumerate(frames[1:], start=1):
        s = time.perf_counter()
        d.feed(f, SR)
        per.append(time.perf_counter() - s)
        if k % rss_every == 0:
            rss_samples.append((k * step, cur_rss_mb()))
    wall = time.perf_counter() - t0
    rss_samples.append((len(per) * step, cur_rss_mb()))  # final point

    audio_dur = len(per) * step
    per_ms = np.array(per) * 1000
    print("\n========== RESULT ==========")
    print(f"  audio processed : {audio_dur:.1f} s  ({len(per)} steps of {step}s)")
    print(f"  wall time       : {wall:.1f} s")
    print(f"  RTF (cumulative): {wall/audio_dur:.2f}   <-- >1.0 means it CAN'T keep up (lag grows)")
    print(f"  per-step ms     : p50={np.percentile(per_ms,50):.0f}  "
          f"p95={np.percentile(per_ms,95):.0f}  max={per_ms.max():.0f}")
    print(f"  budget/step     : {step*1000:.0f} ms  (each step must finish under this for RTF<1)")
    print(f"  peak rss        : {peak_rss_mb()} MB")
    print("============================")

    # H1-vs-H2 trend: does per-step ms RISE over the run (H2) or stay flat (H1)?
    tr = trend(per_ms, step)
    print("\n---------- TREND (H1 flat vs H2 rising) ----------")
    dec = "  ".join(f"{m:.0f}" for m in tr["deciles"])
    print(f"  mean ms / decile: {dec}")
    print(f"  slope           : {tr['slope_ms_per_step']:.3f} ms/step  "
          f"({tr['slope_ms_per_60s']:.1f} ms per 60 s of audio)")
    print(f"  verdict         : {'H2 (rising — diart state growth)' if tr['slope_ms_per_60s'] > 1.0 else 'H1 (flat — pure audio_q compounding)'}")
    print("--------------------------------------------------")

    # RAM-over-time: does diart's OWN RSS grow with meeting duration (this bench never buffers the
    # full recording — that's the service layer — so this isolates diart's own footprint)?
    rs = rss_slope(rss_samples)
    print("\n---------- RSS OVER TIME (diart RAM vs duration) ----------")
    curve = "  ".join(f"{int(a)}s:{int(r)}MB" for a, r in rss_samples if r >= 0)
    print(f"  samples         : {curve}")
    print(f"  rss first/last  : {rs['first_mb']} -> {rs['last_mb']} MB  (peak {rs['peak_mb']} MB)")
    print(f"  growth slope    : {rs['slope_mb_per_min']:.2f} MB per min of audio")
    print(f"  verdict         : {'GROWS (diart RAM scales with duration)' if rs['slope_mb_per_min'] > 5.0 else 'FLAT (diart RAM bounded — linear live-RAM is the service buffer)'}")
    print("-----------------------------------------------------------")

    if csv_path:
        with open(csv_path, "w") as fh:
            fh.write("step_index,elapsed_sec,ms\n")
            for i, ms in enumerate(per_ms):
                fh.write(f"{i},{(i + 1) * step:.3f},{ms:.3f}\n")
        print(f"[bench] wrote per-step CSV → {csv_path}", flush=True)


if __name__ == "__main__":
    main()
