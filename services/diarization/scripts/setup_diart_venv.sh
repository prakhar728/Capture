#!/usr/bin/env bash
# Build the diart engine venv — SEPARATE from the core / DiariZen venvs because diart pins
# torch 2.2.2 (DiariZen pins 2.1.1, the core is torch-free). This venv = core requirements +
# requirements-diart.txt, so the FPM core process can run the diart engine in-process for the
# live (CAPTURE_DIARIZER=diart) path. The venv is gitignored (.venv-diart/); this script makes it
# reproducible. Run from the repo root:  bash scripts/setup_diart_venv.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python3.11}"
VENV=.venv-diart

echo ">> [1/4] create $VENV ($($PY --version 2>&1))"
$PY -m venv "$VENV"
PIP="$VENV/bin/python -m pip"

# setuptools<81: 81+ removed pkg_resources, which pytorch-lightning/lightning_fabric still import.
echo ">> [2/4] pip tooling (pin setuptools<81 for lightning's pkg_resources)"
$PIP install --no-cache-dir -U pip wheel "setuptools<81"

echo ">> [3/4] core + diart requirements (CPU torch 2.2.2 — a few minutes) + pytest (test gate)"
$PIP install --no-cache-dir -r requirements.txt -r requirements-diart.txt "pytest>=8"

# Pre-caches pyannote/segmentation-3.0 (GATED — accept terms on HF + a gated-read token) and the
# ungated wespeaker embedder into ~/.cache/huggingface so runtime loads offline (HF_HUB_OFFLINE=1).
echo ">> [4/4] prefetch diart models (HF token via \$HF_TOKEN or ~/.cache/huggingface/token)"
"$VENV/bin/python" scripts/prefetch_diart_models.py

echo ">> verify"
"$VENV/bin/python" -c "import diart, torch; print('diart', diart.__version__, '| torch', torch.__version__)"
echo ">> DIART_VENV_READY"
