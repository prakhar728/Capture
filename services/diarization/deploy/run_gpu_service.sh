#!/usr/bin/env bash
# Start the DiariZen post engine as a FastAPI service on the GPU box (port 8086).
# Run AFTER deploy/setup_gpu_box.sh. The model must already be cached (setup step 7).
#
#   cd ~/diarization && bash deploy/run_gpu_service.sh        # foreground
#   (or)  nohup bash deploy/run_gpu_service.sh > ~/service.log 2>&1 &
#
# Token: pass CAPTURE_DIARIZE_TOKEN in the environment (must match the caller's CONCLAVE_DIARIZE_TOKEN).
# Defaults to the dev token for local-stack testing.
set -e
cd "$(dirname "$0")/.."                                   # services/diarization
export CAPTURE_DIARIZER=diarizen
export CAPTURE_DIARIZE_TOKEN="${CAPTURE_DIARIZE_TOKEN:-dev-diarize-token}"
export CAPTURE_DIARIZEN_DEVICE="${CAPTURE_DIARIZEN_DEVICE:-cuda}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1           # model is pre-cached → no network egress
exec .venv-diarizen/bin/uvicorn service:app --host 0.0.0.0 --port "${PORT:-8086}"
