"""Configuration for capture's acoustic-diarization service.

Ported from FPM-diarizen-prod `config.py` (feat/diarization-buildout @ 03546ff), reduced to ONLY
the diarization knobs. Two deliberate differences from the donor:

  1. Env keys are `CAPTURE_*`, not `FPM_*` (this is capture's namespace; see the recato→capture env
     rename). The *attribute* names (DIARIZATION_ENGINE, DIARIZE_CHUNK_SEC, …) are kept identical to
     the donor so the ported engine code and tests are byte-for-byte the same logic — only the
     os.environ lookup strings changed.
  2. NOTHING about identity / the voiceprint store / consent is here. capture diarizes; it never
     identifies. The CAM++ model below is the ephemeral cross-window *linker* embedder (R4), not an
     identity matcher — same model, different job, no store.

The defaults are the donor's validated production operating point (batch=1, unchunked, auto-chunk at
15 min beyond a 30-min cap). Changing a default would diverge from the validated engine — don't.
"""
from __future__ import annotations

import os
from pathlib import Path

# Optional local `.env` next to this package (real env vars still win). No-op if absent.
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ModuleNotFoundError:
    pass

SERVICE_NAME = "capture-diarization"
SERVICE_VERSION = "0.1.0"

# --- audio ---
TARGET_SAMPLE_RATE = 16_000  # all internal processing is 16 kHz mono

# --- linker embedder (ephemeral cross-window CAM++; NOT identity, NOT a store) ---
MODELS_DIR = Path(os.environ.get("CAPTURE_MODELS_DIR", str(Path(__file__).resolve().parent.parent / "models")))

# In-person recording is streamed to an EPHEMERAL file on the CVM's ENCRYPTED disk (not buffered in RAM) —
# staged for the meeting-end Conclave upload + DiariZen post-pass, then DELETED at finalize. This is NOT the
# user's saved copy (that's the separate consented Conclave #30 path). In prod this must point at a real
# encrypted-volume path (e.g. /app/recordings), NOT tmpfs. Default = a local dir for dev/tests.
RECORDING_DIR = os.environ.get("CAPTURE_RECORDING_DIR", str(Path(__file__).resolve().parent.parent / "recordings"))
ID_EMBEDDING_MODEL = os.environ.get("CAPTURE_LINK_EMBED", "campplus")
ID_EMBEDDER_PATH = MODELS_DIR / f"{ID_EMBEDDING_MODEL}.onnx"
ID_EMBEDDING_DIM = int(os.environ.get("CAPTURE_LINK_EMBED_DIM", "512"))
# Window-canonicalization for the embedder (see the donor's docs/embedder-bench.md): embed
# fixed-length windows and average so arbitrary-length spans map into one space. 0 = off.
EMBED_WINDOW_SEC = float(os.environ.get("CAPTURE_EMBED_WINDOW_SEC", "2.0"))
EMBED_HOP_SEC = float(os.environ.get("CAPTURE_EMBED_HOP_SEC", "1.0"))

# --- linker matching thresholds (cosine tiers; reused centroid math, no store) ---
MATCH_ACCEPT = float(os.environ.get("CAPTURE_MATCH_ACCEPT", "0.45"))       # >= → MATCH
MATCH_REJECT = float(os.environ.get("CAPTURE_MATCH_REJECT", "0.35"))       # <  → UNKNOWN
AMBIGUOUS_MARGIN = float(os.environ.get("CAPTURE_AMBIGUOUS_MARGIN", "0.10"))
SCORE_ALPHA = float(os.environ.get("CAPTURE_SCORE_ALPHA", "15.5"))
SCORE_BETA = float(os.environ.get("CAPTURE_SCORE_BETA", "-7.67"))

# --- engine selection ---
# diart  → live/in-person acoustic diarization on CPU (streaming)
# diarizen → post-meeting batch re-clustering on GPU (authoritative)
# remote → torch-free caller forwards audio to a standalone diarizen box, identity-free
# deepgram → managed cloud diarization+ASR (streaming live / batch post-pass); torch-free, no venv
# Each self-hosted engine pins an incompatible torch, so each lives in its OWN venv; the import stays lazy.
DIARIZATION_ENGINE = os.environ.get("CAPTURE_DIARIZER", "diart")  # diart | diarizen | remote | deepgram

# --- diart live tuning knobs (Track 0 policy surface; swept by Track C) ---
DIART_STEP = float(os.environ.get("CAPTURE_DIART_STEP", "0.5"))       # diart sliding-window hop
DIART_LATENCY = float(os.environ.get("CAPTURE_DIART_LATENCY", "0.5")) # must satisfy step<=latency<=5.0
DIART_SEGMENTATION = os.environ.get("CAPTURE_DIART_SEGMENTATION", "pyannote/segmentation-3.0")
DIART_EMBEDDING = os.environ.get("CAPTURE_DIART_EMBEDDING", "pyannote/wespeaker-voxceleb-resnet34-LM")

# --- remote engine (the live→post handoff target, or a torch-free caller) ---
DIARIZER_REMOTE_URL = os.environ.get("CAPTURE_DIARIZER_URL", "")
DIARIZER_REMOTE_TOKEN = os.environ.get("CAPTURE_DIARIZE_TOKEN", "")
DIARIZER_REMOTE_TIMEOUT = float(os.environ.get("CAPTURE_DIARIZER_TIMEOUT", "600"))

# --- Deepgram engine (CAPTURE_DIARIZER=deepgram live/batch; CAPTURE_TRANSCRIBER=deepgram) ----------
# Managed cloud diarization + ASR. The live engine bridges the mic PCM to Deepgram's streaming WS; the
# batch engine (worker) POSTs the recording to /v1/listen and maps utterances → g{N} spans WITH text.
# mip_opt_out is ALWAYS sent (no third-party retention — the confidential posture). Key lives in env
# only (capture/.env local, sealed env in prod) — never in git.
DEEPGRAM_API_KEY = os.environ.get("CAPTURE_DEEPGRAM_API_KEY", "")
DEEPGRAM_HOST = os.environ.get("CAPTURE_DEEPGRAM_HOST", "api.deepgram.com")   # api.eu.deepgram.com for EU
DEEPGRAM_MODEL = os.environ.get("CAPTURE_DEEPGRAM_MODEL", "nova-3")
DEEPGRAM_TIMEOUT = float(os.environ.get("CAPTURE_DEEPGRAM_TIMEOUT", "300"))   # batch POST ceiling
# live span-builder tuning (M2) — mirror diart's close semantics so labels feel the same
DEEPGRAM_GAP_SEC = float(os.environ.get("CAPTURE_DEEPGRAM_GAP_SEC", "0.6"))
DEEPGRAM_MAX_SPAN_SEC = float(os.environ.get("CAPTURE_DEEPGRAM_MAX_SPAN_SEC", "10.0"))
DEEPGRAM_UTTERANCE_END_MS = os.environ.get("CAPTURE_DEEPGRAM_UTTERANCE_END_MS", "1000")

# --- transcriber selection (in-person live ASR) ---
# near     → NEAR Whisper per-span (the default, unchanged)
# deepgram → text comes from the SAME Deepgram live stream as diarization (requires CAPTURE_DIARIZER=deepgram)
TRANSCRIBER_ENGINE = os.environ.get("CAPTURE_TRANSCRIBER", "near")  # near | deepgram

# --- DiariZen windowing / long-meeting safety (the validated operating point) ---
DIARIZEN_MAX_CLIP_SEC = float(os.environ.get("CAPTURE_DIARIZEN_MAX_CLIP_SEC", "1800"))   # 30-min chunk-ON threshold
DIARIZE_CHUNK_SEC = float(os.environ.get("CAPTURE_DIARIZE_CHUNK_SEC", "0"))              # 0 = unchunked (most accurate)
DIARIZE_AUTOCHUNK_SEC = float(os.environ.get("CAPTURE_DIARIZE_AUTOCHUNK_SEC", "900"))    # auto-window over-cap clips at 15 min
DIARIZE_LINK_THRESH = float(os.environ.get("CAPTURE_DIARIZE_LINK_THRESH", str(MATCH_ACCEPT)))  # cross-window stitch floor
DIARIZEN_DEVICE = os.environ.get("CAPTURE_DIARIZEN_DEVICE", "auto")                      # auto | cpu | cuda
DIARIZEN_BATCH = int(os.environ.get("CAPTURE_DIARIZEN_BATCH", "1"))                      # per-stream VRAM lever (1 ≈ 0.67 GB)
DIARIZEN_MODEL = os.environ.get("CAPTURE_DIARIZEN_MODEL", "BUT-FIT/diarizen-wavlm-large-s80-md")  # Track A's swap seam

# --- meeting-end handoff (live deployment → authoritative post deployment) ---
POSTPASS_URL = os.environ.get("CAPTURE_POSTPASS_URL", "")        # where the live box POSTs the recording
POSTPASS_TOKEN = os.environ.get("CAPTURE_POSTPASS_TOKEN", "")

# --- in-person ASR (P3): NEAR Whisper, the same endpoint Conclave's _transcribe used ---
TRANSCRIPTION_SERVICE_URL = os.environ.get("CAPTURE_TRANSCRIPTION_SERVICE_URL", "")
TRANSCRIPTION_SERVICE_TOKEN = os.environ.get("CAPTURE_TRANSCRIPTION_SERVICE_TOKEN", "")
TRANSCRIPTION_MODEL = os.environ.get("CAPTURE_TRANSCRIPTION_MODEL", "openai/whisper-large-v3")
# #36: force the decode language (default English). near.ai Whisper auto-detects per span otherwise,
# which mis-detects + garbles short/accented English spans. Set "" to restore auto-detect.
# NOTE: "whisper-1" 404s on near.ai — only openai/whisper-large-v3 works there (hence the default above).
TRANSCRIPTION_LANGUAGE = os.environ.get("CAPTURE_TRANSCRIPTION_LANGUAGE", "en")

# --- in-person publish (P2): Redis stream Conclave's consumer reads (same as the online path) ---
REDIS_URL = os.environ.get("CAPTURE_REDIS_URL", os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
SEGMENT_STREAM = os.environ.get("CAPTURE_SEGMENT_STREAM", "transcription_segments")

# --- in-person recording upload (P2): where capture sends the buffered recording (Conclave owns audio) ---
CONCLAVE_AUDIO_CHUNK_URL = os.environ.get("CAPTURE_CONCLAVE_AUDIO_CHUNK_URL", "")
CONCLAVE_AUDIO_CHUNK_TOKEN = os.environ.get("CAPTURE_CONCLAVE_AUDIO_CHUNK_TOKEN", "")

# --- in-person finalize trigger: capture POSTs Conclave's meeting-completed webhook at meeting-end
#     (online gets this from the bot; in-person has no bot) → Conclave finalizes (DiariZen + VFTE identity).
CONCLAVE_WEBHOOK_URL = os.environ.get("CAPTURE_CONCLAVE_WEBHOOK_URL", "")

# --- diarization JOB QUEUE (Task #16): durable Redis-Streams worker mode -------------------------
# The worker XREADGROUPs `diarize_jobs` (on the SAME Redis as Conclave — REDIS_URL), fetches the
# recording by reference (audio_ref → Conclave's service-token-gated audio endpoint), runs the engine,
# and POSTs `{job_id, segments}` to the job's callback_url. The stream/group/hash names + payload shape
# are a wire contract shared with Conclave's connectors/jobs/queue.py — keep them in sync.
DIARIZE_JOBS_STREAM = os.environ.get("CAPTURE_DIARIZE_JOBS_STREAM", "diarize_jobs")
DIARIZE_JOBS_GROUP = os.environ.get("CAPTURE_DIARIZE_JOBS_GROUP", "diarize-workers")
DIARIZE_JOBS_CONSUMER = os.environ.get("CAPTURE_DIARIZE_JOBS_CONSUMER", "diarize-worker-1")
DIARIZE_JOBS_MAX_ATTEMPTS = int(os.environ.get("CAPTURE_DIARIZE_JOBS_MAX_ATTEMPTS", "3"))
DIARIZE_JOBS_RECLAIM_IDLE_MS = int(os.environ.get("CAPTURE_DIARIZE_JOBS_RECLAIM_IDLE_MS", "60000"))
DIARIZE_JOBS_BLOCK_MS = int(os.environ.get("CAPTURE_DIARIZE_JOBS_BLOCK_MS", "5000"))
# Bearer the worker presents to Conclave's audio-fetch endpoint + result callback (best-effort auth).
AUDIO_FETCH_TOKEN = os.environ.get("CAPTURE_AUDIO_FETCH_TOKEN", "")
RESULT_CALLBACK_TOKEN = os.environ.get("CAPTURE_DIARIZE_RESULT_TOKEN", "")
AUDIO_FETCH_TIMEOUT = float(os.environ.get("CAPTURE_AUDIO_FETCH_TIMEOUT", "120"))

# --- Task #16 HTTP-fronted claim transport (Option A): PROD path for an off-CVM GPU worker ---------
# When CAPTURE_DIARIZE_JOBS_BASE_URL is set, the worker runs in HTTP-claim mode: it has NO Redis and
# dials OUT to Conclave's public gateway over :443 (no SSH into the CVM, no exposed Redis). It claims
# jobs at `{base}/claim`, keeps the lease warm with `{base}/{job_id}/heartbeat`, fetches the audio by
# reference, and POSTs the result to the job payload's callback_url (the server acks the stream entry).
# Empty → direct-Redis mode (REDIS_URL), the local/co-located path. Base e.g. https://<conclave>/api/diarize/jobs.
DIARIZE_JOBS_BASE_URL = os.environ.get("CAPTURE_DIARIZE_JOBS_BASE_URL", "")
# The claim/heartbeat bearer = Conclave's worker service token (same value as RESULT_CALLBACK_TOKEN).
DIARIZE_CLAIM_TOKEN = os.environ.get("CAPTURE_DIARIZE_RESULT_TOKEN", "")
DIARIZE_CLAIM_POLL_SEC = float(os.environ.get("CAPTURE_DIARIZE_CLAIM_POLL_SEC", "2.0"))   # idle poll gap
DIARIZE_HEARTBEAT_SEC = float(os.environ.get("CAPTURE_DIARIZE_HEARTBEAT_SEC", "30.0"))    # lease keep-alive
DIARIZE_CLAIM_TIMEOUT = float(os.environ.get("CAPTURE_DIARIZE_CLAIM_TIMEOUT", "30"))      # per-HTTP-call timeout
