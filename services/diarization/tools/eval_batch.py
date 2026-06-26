"""DiariZen resource sweep — one (minutes, batch, chunk_sec) config per process.

Run ONE config so peak RAM/VRAM are clean and an OOM in one config doesn't kill the others:
    PYTHONPATH=. CAPTURE_DIARIZER=diarizen .venv-diarizen/bin/python tools/eval_batch.py <minutes> <batch> <chunk_sec>
e.g.  tools/eval_batch.py 14 1 0      # 14-min single-pass, batch=1  (may OOM on a small GPU)
      tools/eval_batch.py 14 32 420   # 14-min windowed at 7-min chunks, batch=32

batch → config.DIARIZEN_BATCH (segmentation/embedding batch size; VRAM↔speed lever).
chunk_sec → config.DIARIZE_CHUNK_SEC (0 = single-pass; >0 = windowed + linker).
"""
import glob
import json
import subprocess
import sys
import time

import numpy as np
import soundfile as sf

from diarization import config
from diarization.diarizen_engine import DiariZenDiarizer

SR = 16_000
MIN = float(sys.argv[1]); BATCH = int(sys.argv[2]); CHUNK = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0


def _rss():
    for l in open("/proc/self/status"):
        if l.startswith("VmHWM:"):
            return int(l.split()[1]) // 1024
    return -1


def _vram():
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.split()
    return int(o[0]) if o else -1


def main():
    fix = sorted(glob.glob("tests/fixtures/speakers/*.wav"))
    base = np.concatenate([sf.read(f, dtype="float32")[0] for f in fix])
    target = int(MIN * 60 * SR)
    clip = np.tile(base, target // len(base) + 1)[:target]
    config.DIARIZEN_BATCH = BATCH
    config.DIARIZE_CHUNK_SEC = CHUNK
    config.DIARIZEN_MAX_CLIP_SEC = 0          # disable the pre-load reject so single-pass is actually attempted
    d = DiariZenDiarizer(offline=False)
    d.start("e")
    step = int(0.5 * SR)
    t0 = time.monotonic()
    try:
        for i in range(0, len(clip), step):
            d.feed(clip[i:i + step], SR)
        segs = d.finish()
    except Exception as e:  # noqa: BLE001 — capture OOM/etc as a result, not a crash
        print("RESULT", json.dumps({"minutes": round(MIN, 1), "batch": BATCH, "chunk_sec": CHUNK,
                                    "error": type(e).__name__, "detail": str(e)[:160], "vram_mb": _vram()}))
        return
    el = time.monotonic() - t0
    dur = len(clip) / SR
    print("RESULT", json.dumps({
        "minutes": round(dur / 60, 1), "batch": BATCH, "chunk_sec": CHUNK,
        "segments": len(segs), "speakers": sorted({s.local_speaker for s in segs}),
        "vram_mb": _vram(), "peak_rss_mb": _rss(), "elapsed_sec": round(el, 1),
        "rtf": round(el / dur, 3), "auto_chunked": any(str(s.local_speaker).startswith("g") for s in segs)}))


if __name__ == "__main__":
    main()
