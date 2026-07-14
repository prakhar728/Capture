#!/usr/bin/env bash
set -euo pipefail
POLICY="${CAPTURE_POLICY:-prod}"
F="$(dirname "$0")/policies/${POLICY}.env"
[ -f "$F" ] || { echo "no policy file: $F" >&2; exit 1; }
set -a; source "$F"; set +a
export CAPTURE_POLICY CAPTURE_RUN_ID="${CAPTURE_RUN_ID:-$POLICY}"
exec "$@"      # e.g. ./run_policy.sh python bench_rtf.py 60 "$CAPTURE_DIART_STEP"
