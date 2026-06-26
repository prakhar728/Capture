#!/usr/bin/env bash
# P1 GPU validation — DiariZen real-model smoke + VRAM + RTF on a GPU box (io.net / fractal / any CUDA host).
#
# Validates the LAST open P1 gate item: capture's ported DiariZen post engine actually loads + decodes on
# a real GPU, emits {start,end,local_speaker}, the windowed+linker path fires on a long clip, and peak VRAM
# matches the operating point (~0.67 GB @ batch=1). Eval-only: DiariZen weights are CC-BY-NC.
#
# USAGE (run from inside services/diarization/ after rsync'ing it to the box):
#   export HF_TOKEN=hf_...                 # to fetch the DiariZen weights once (then cached/offline)
#   bash scripts/gpu_validate_p1.sh
#
# Prereqs on the box: python3.11, git, ffmpeg, an NVIDIA GPU with CUDA driver (nvidia-smi works).
set -euo pipefail
cd "$(dirname "$0")/.."                                   # services/diarization

VENV=".venv-diarizen"
PYBIN="${PYBIN:-python3}"                                 # box has 3.10; 3.11 also fine
echo "== GPU present =="; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "no GPU"; exit 1; }

echo "== build the diarizen venv (torch 2.1.1+cu121 pin-set) =="
"$PYBIN" -m venv "$VENV"
"$VENV/bin/pip" -q install --upgrade pip
"$VENV/bin/pip" -q install -r requirements-diarizen.txt
# DiariZen package + its vendored pyannote-audio fork (not on PyPI) — see requirements-diarizen.txt header
if [ ! -d /tmp/DiariZen ]; then git clone -q https://github.com/BUTSpeechFIT/DiariZen /tmp/DiariZen; fi
"$VENV/bin/pip" -q install -e /tmp/DiariZen/pyannote-audio --no-deps
"$VENV/bin/pip" -q install -e /tmp/DiariZen --no-deps
"$VENV/bin/pip" -q install "numpy==1.26.4"               # re-pin (a transitive dep may bump to 2.x)

echo "== prefetch the DiariZen model (once; then runtime is offline) =="
HF_TOKEN="${HF_TOKEN:-}" "$VENV/bin/python" scripts/prefetch_diarizen_model.py || {
  echo "!! model prefetch failed — set HF_TOKEN (needs access to BUT-FIT/diarizen-wavlm-large-s80-md)"; exit 1; }

echo "== run the validation (peak VRAM + RTF + segment shape; windowed+linker on a long clip) =="
CAPTURE_DIARIZER=diarizen "$VENV/bin/python" - <<'PY'
import time, numpy as np, soundfile as sf, subprocess, glob
from diarization.diarizen_engine import DiariZenDiarizer
from diarization import config

SR = 16_000
def vram_mb():
    out = subprocess.run(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    return int(out[0]) if out else -1

# build a clip from the in-repo AMI fixtures; tile it out to force the windowed+linker path (>30 min)
fix = sorted(glob.glob("tests/fixtures/speakers/*.wav"))
base = np.concatenate([sf.read(f, dtype="float32")[0] for f in fix])           # ~12 s, 2 speakers
short = np.tile(base, 3)                                                         # short single-pass clip
long  = np.tile(base, int((31*60) / (len(base)/SR)) + 1)                        # >31 min → auto-chunk fires

for name, audio in [("short single-pass", short), ("long (windowed+linker)", long)]:
    d = DiariZenDiarizer()
    d.start("val");
    step = int(0.5*SR)
    for i in range(0, len(audio), step): d.feed(audio[i:i+step], SR)
    base_vram = vram_mb(); t0 = time.monotonic()
    segs = d.finish()
    dur = len(audio)/SR; rtf = (time.monotonic()-t0)/dur
    peak = vram_mb()
    labels = sorted({s.local_speaker for s in segs})
    shape_ok = all(set(s.__dataclass_fields__)=={"start","end","local_speaker"} for s in segs)
    print(f"[{name:24}] dur={dur:6.0f}s segs={len(segs):4d} speakers={labels} "
          f"VRAM~{peak} MB RTF={rtf:.3f} 3-field={shape_ok}")
print("\nPASS if: both rows emit segments, speakers detected, VRAM in the ~0.7-2 GB range @ batch=1, "
      "and the long row's segment ids are stitched g* labels (linker fired).")
PY
echo "== done. (eval only — DiariZen weights are CC-BY-NC; do not ship commercially) =="
