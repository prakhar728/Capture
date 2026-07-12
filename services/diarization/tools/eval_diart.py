"""diart accuracy eval — DER vs the same constructed gold used by eval_diarizen.py.

Runs the LIVE engine (diart, streaming) on the alternating labeled-fixture clip and scores DER with
pyannote.metrics, so the number is directly comparable to the DiariZen post-engine eval (head-to-head:
live vs post on identical audio + gold). diart is the fast live engine; DiariZen is the accurate post
engine — this quantifies that gap on real hardware.

Run in the DIART venv (torch 2.2.2; separate from the diarizen venv):
    HF_TOKEN=hf_... CAPTURE_DIARIZER=diart .venv-diart/bin/python tools/eval_diart.py
"""
import glob
import json
import os
import time

import numpy as np
import soundfile as sf

from diarization import config
from diarization.diart_engine import DiartDiarizer

SR = 16_000
FIX = sorted(glob.glob("tests/fixtures/speakers/*.wav"))
_WAV = {p.split("/")[-1].replace(".wav", ""): sf.read(p, dtype="float32")[0] for p in FIX}
_TURNS = [("spkA_1", "Alice"), ("spkB_1", "Bob"), ("spkA_2", "Alice"),
          ("spkB_1", "Bob"), ("spkA_1", "Alice"), ("spkB_1", "Bob")]


def _build(repeats):
    parts, gold, t = [], [], 0.0
    for _ in range(repeats):
        for name, who in _TURNS:
            a = _WAV[name]
            dur = len(a) / SR
            parts.append(a)
            gold.append((t, t + dur, who))
            t += dur
    return np.concatenate(parts), gold


def _ann(spans):
    from pyannote.core import Annotation, Segment
    a = Annotation()
    for s, e, lab in spans:
        a[Segment(s, e)] = lab
    return a


def _der(ref, hyp):
    from pyannote.metrics.diarization import DiarizationErrorRate
    return float(DiarizationErrorRate()(_ann(ref), _ann(hyp)))


def _peak_rss_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return -1


def main():
    import torch
    audio, gold = _build(1)                       # ~24 s alternating
    # Honor the swept policy cell (DIART-SWEEP): step/latency from config (CAPTURE_DIART_STEP/LATENCY),
    # offline from env (models are cached on the CVM → CAPTURE_DIART_OFFLINE=1 for the offline sweep;
    # default 0 keeps the standalone "fetch gated segmentation-3.0 once" behavior).
    step_sec = config.DIART_STEP
    offline = os.environ.get("CAPTURE_DIART_OFFLINE", "0") == "1"
    d = DiartDiarizer(step=step_sec, latency=config.DIART_LATENCY, offline=offline)
    d.start("eval")
    step = int(step_sec * SR)
    segs = []
    t0 = time.monotonic()
    for i in range(0, len(audio), step):
        segs += list(d.feed(audio[i:i + step], SR))
    segs += list(d.finish())
    elapsed = time.monotonic() - t0
    dur = len(audio) / SR
    hyp = [(s.start, s.end, s.local_speaker) for s in segs]
    rec = {"engine": "diart", "device": "cpu",   # diart_engine forces device=cpu
           "step_sec": step_sec, "offline": offline,
           "dur_sec": round(dur, 1), "segments": len(segs),
           "hyp_speakers": sorted({s.local_speaker for s in segs}),
           "gold_speakers": sorted({g[2] for g in gold}),
           "DER": round(_der(gold, hyp), 4), "peak_rss_mb": _peak_rss_mb(),
           "elapsed_sec": round(elapsed, 1), "rtf": round(elapsed / dur, 3)}
    print("RESULT", json.dumps(rec))
    with open("EVAL-DIART.json", "w") as f:
        json.dump(rec, f, indent=2)


if __name__ == "__main__":
    main()
