"""DiariZen accuracy eval — DER vs a constructed gold, single-pass + the real >30-min auto-chunk path.

We build the clip ourselves by concatenating labeled AMI fixtures (spkA=Alice, spkB=Bob) in a known
alternating sequence, so the gold diarization is exact. Then we run the ported DiariZen engine and score
DER with pyannote.metrics (optimal label mapping, so 'g3'↔'Alice' is handled). Two conditions:

  1. single-pass  — short alternating clip, unwindowed (config.DIARIZE_CHUNK_SEC=0, under the cap).
  2. auto-chunk   — the SAME pattern tiled past DIARIZEN_MAX_CLIP_SEC (30 min) so finish() auto-windows
                    at DIARIZE_AUTOCHUNK_SEC and stitches windows with the ephemeral CAM++ linker.
                    Confirms the long-meeting path: auto-chunk fires (g* labels) and DER stays sane.

Run in the diarizen venv (pyannote.metrics is in requirements-diarizen.txt):
    CAPTURE_DIARIZER=diarizen .venv-diarizen/bin/python tools/eval_diarizen.py
Prints RESULT/DER lines and writes EVAL-RESULTS.json.
"""
import glob
import json
import subprocess
import time

import numpy as np
import soundfile as sf

from diarization import config
from diarization.diarizen_engine import DiariZenDiarizer

SR = 16_000
FIX = sorted(glob.glob("tests/fixtures/speakers/*.wav"))
_WAV = {p.split("/")[-1].replace(".wav", ""): sf.read(p, dtype="float32")[0] for p in FIX}

# spkA = Alice, spkB = Bob. Alternating turns → unambiguous 2-speaker gold.
_TURNS = [("spkA_1", "Alice"), ("spkB_1", "Bob"), ("spkA_2", "Alice"),
          ("spkB_1", "Bob"), ("spkA_1", "Alice"), ("spkB_1", "Bob")]


def _vram():
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.split()
    return int(o[0]) if o else -1


def _build(repeats: int):
    """Concatenate the turn sequence `repeats` times → (audio, gold spans [(start,end,name)])."""
    audio_parts, gold, t = [], [], 0.0
    for _ in range(repeats):
        for name, who in _TURNS:
            a = _WAV[name]
            dur = len(a) / SR
            audio_parts.append(a)
            gold.append((t, t + dur, who))
            t += dur
    return np.concatenate(audio_parts), gold


def _annotation(spans):
    from pyannote.core import Annotation, Segment
    ann = Annotation()
    for s, e, label in spans:
        ann[Segment(s, e)] = label
    return ann


def _der(ref_spans, hyp_spans):
    from pyannote.metrics.diarization import DiarizationErrorRate
    return float(DiarizationErrorRate()(_annotation(ref_spans), _annotation(hyp_spans)))


def _run(label, audio, gold, chunk_sec):
    config.DIARIZE_CHUNK_SEC = chunk_sec
    d = DiariZenDiarizer(offline=False)
    d.start("eval")
    step = int(0.5 * SR)
    for i in range(0, len(audio), step):
        d.feed(audio[i:i + step], SR)
    t0 = time.monotonic()
    segs = d.finish()
    elapsed = time.monotonic() - t0
    dur = len(audio) / SR
    hyp = [(s.start, s.end, s.local_speaker) for s in segs]
    labels = sorted({s.local_speaker for s in segs})
    der = _der(gold, hyp)
    auto_chunked = any(str(s.local_speaker).startswith("g") for s in segs)
    rec = {"condition": label, "dur_sec": round(dur, 1), "segments": len(segs),
           "hyp_speakers": labels, "gold_speakers": sorted({g[2] for g in gold}),
           "DER": round(der, 4), "vram_mb": _vram(), "rtf": round(elapsed / dur, 3),
           "auto_chunked": auto_chunked}
    print("RESULT", json.dumps(rec))
    return rec


def main():
    import torch
    print("RESULT", json.dumps({"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                                "cuda": torch.cuda.is_available()}))
    results = []
    short_audio, short_gold = _build(1)                 # ~36 s
    results.append(_run("single-pass", short_audio, short_gold, 0))

    # tile past the 30-min cap so finish() auto-windows (default DIARIZE_AUTOCHUNK_SEC=900)
    cap_min = config.DIARIZEN_MAX_CLIP_SEC / 60.0
    per_rep = sum(len(_WAV[n]) for n, _ in _TURNS) / SR
    reps = int((cap_min * 60 + 120) / per_rep) + 1       # > cap by ~2 min
    long_audio, long_gold = _build(reps)
    print(f"RESULT building long clip: {len(long_audio)/SR/60:.1f} min ({reps} reps) — auto-chunk cap is {cap_min:.0f} min")
    results.append(_run("auto-chunk-30min+", long_audio, long_gold, 0))

    with open("EVAL-RESULTS.json", "w") as f:
        json.dump(results, f, indent=2)
    print("RESULT wrote EVAL-RESULTS.json")


if __name__ == "__main__":
    main()
