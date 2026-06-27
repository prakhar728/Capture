#!/usr/bin/env bash
# Idempotent DiariZen GPU-box setup — run ON the box after rsync'ing services/diarization/ to ~/diarization.
# Stands up the DiariZen post engine natively in a venv (torch 2.1.1+cu121) and warms the model cache.
# Proven on io.net Tesla T4 (Ubuntu 22.04, Python 3.10). See GPU-SETUP.md for the full runbook + gotchas.
#
#   ssh <box>   then:   cd ~/diarization && bash deploy/setup_gpu_box.sh
#
# No HF token needed — BUT-FIT/diarizen-wavlm-large-s80-md is PUBLIC. (Do NOT use scripts/
# prefetch_diarizen_model.py — it's stale: imports the old `fpm.` layout + wrongly requires a token.)
set -e
cd "$(dirname "$0")/.."                                   # services/diarization
VENV=".venv-diarizen"

echo "[1/8] system deps (python venv + ffmpeg) — the box often ships WITHOUT python3-venv"
sudo apt-get update -qq
sudo apt-get install -y -qq python3-venv python3-pip ffmpeg

echo "[2/8] venv"
[ -d "$VENV" ] || python3 -m venv "$VENV"
"$VENV/bin/pip" -q install --upgrade pip

echo "[3/8] torch 2.1.1+cu121 + pyannote stack (requirements-diarizen.txt)"
"$VENV/bin/pip" -q install -r requirements-diarizen.txt

echo "[4/8] DiariZen from source (NOT on PyPI) — pin a known-good commit to avoid API drift"
[ -d /tmp/DiariZen ] || git clone -q https://github.com/BUTSpeechFIT/DiariZen /tmp/DiariZen
"$VENV/bin/pip" -q install -e /tmp/DiariZen/pyannote-audio --no-deps
"$VENV/bin/pip" -q install -e /tmp/DiariZen --no-deps

echo "[5/8] DiariZen runtime extras that --no-deps SKIPS (the import dies on missing 'semver' without these)"
"$VENV/bin/pip" -q install semver omegaconf rich tensorboardX
"$VENV/bin/pip" -q install "numpy==1.26.4"               # re-pin: a transitive dep bumps numpy to 2.x

echo "[6/8] FastAPI service runtime stack (so service.py can serve /diarize)"
"$VENV/bin/pip" -q install "fastapi>=0.115,<1.0" "uvicorn[standard]>=0.30" \
  "python-multipart>=0.0.9" "httpx>=0.27" "redis>=5.0" "python-dotenv>=1.0"

echo "[7/8] warm the model cache via CAPTURE's engine (public; one-time online)"
CAPTURE_DIARIZER=diarizen HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 "$VENV/bin/python" - <<'PY'
from diarization.diarizen_engine import DiariZenDiarizer
DiariZenDiarizer(offline=False)._load()
print("MODEL_CACHED_OK")
PY

echo "[8/8] quick GPU sanity"
"$VENV/bin/python" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"
echo "SETUP DONE — start the service with:  bash deploy/run_gpu_service.sh"
