# RTX 3090 @ fractal — Task #16 worker deploy RUN LOG

> Live log of actually deploying + testing the Task #16 DiariZen queue worker on the shared RTX 3090
> box (`shaperotator@fractal.ln.soc1024.com`, via HTTP-CONNECT proxy :443). Runbook = `GPU-SETUP-rtx3090-fractal.md`.
> Each step records the exact command + the observed result, so this doubles as the deferred "real GPU
> E2E" evidence. Status legend: ✅ done · ▶ running · ⏸ blocked · ⬜ not started.

## Target
- Code source (Mac): `…/capture-jobs-queue/services/diarization/` (feat/jobs-and-queuing worktree, uncommitted)
- Box dest: `~/capture-diarization/` · engine venv reused: `~/diarizen/.venv` (torch 2.1.1+cu121, DiariZen, CUDA)

## Steps
- ✅ **1. rsync worker code** → `~/capture-diarization/`
- ✅ **2. add deps** `redis` + `fakeredis` to `~/diarizen/.venv`
- ✅ **3a. GPU smoke** — fixture WAV → real DiariZen via `worker.process_job` (no network)
- ✅ **3b. full E2E (record→job→callback)** — PASSED end-to-end via the queue (see result below)
- ⬜ 7. remove old `~/diarizen/app` — only after 3a/3b green

### 2026-06-29 — Step 3b ▶ full E2E bring-up
- **Closed the pre-existing NATIVE stack** (user-authorized): native redis(6379), FPM uvicorn(8085),
  diart(8087), Conclave web next-server(3001), native conclave-api from `personal/conclave`(8000).
- **Branch wiring (revert after):** edited `docker-compose.local.yml` + `docker-compose.migrated.yml` to
  mount `./conclave-jobs-queue:/app` for conclave-api + add `CONCLAVE_DIARIZE_JOBS=queue`,
  `CONCLAVE_AUDIO_FETCH_URL`/`CONCLAVE_DIARIZE_RESULT_CALLBACK_URL=http://localhost:8000/api/diarize/*`.
  (redis port briefly 6380 during the native-redis conflict, reverted to 6379 once native stack closed.)
- **Stack up** (docker, standard ports): conclave-api:8000 (branch confirmed — `/api/diarize/*` routes +
  `JOBS=queue`), conclave-web:3001, fpm-backend:8085, capture-diarize-diart:8087, redis:6379.
- **Worker on box** via reverse tunnels `ssh -R 6379:localhost:6379 -R 8000:localhost:8000`,
  `REDIS_URL=redis://localhost:6379/0`, `CAPTURE_DIARIZE_JOBS_BLOCK_MS=1000` (5s blocking reads were
  dropped by the :443 proxy → short-poll fixed it). Worker draining `diarize_jobs` cleanly.
- **Connectivity probe PASSED:** synthetic job → worker claimed it (status=processing, attempt 1) and
  fetched `…/api/diarize/audio/__probe…` → **404** (expected; proves box→conclave reverse tunnel). Cleaned up.
- **Ready:** record an in-person meeting at `http://localhost:3001` → watch `diarize_jobs` + worker log
  + meeting `resolved_speakers`.
- Note: GPU was never down — a stale `gpu take` claim from a restarted worker was released; card idle/free.

### 2026-06-29 — Step 3b ✅ E2E RESULT (real in-person recording via the Conclave UI)
Recorded an in-person meeting in the UI (`http://localhost:3001`), session `inperson-1782752089208-so8eyp`,
workspace `ws_12c4a59c`. **The full Task #16 queue path ran end-to-end on the RTX 3090:**
- Finalize **submitted** job `4e0fc5c6032e45d8943bf195aaecf3b3` to `diarize_jobs` (not a blocking call).
- Worker **claimed → ran real DiariZen → POST `/api/diarize/result` → 200 → acked**; worker log:
  `job 4e0fc5c6… done (11 segs, 26.2s)`. Job hash ended `status=done, reconciled=1`.
- Conclave **reconciled** authoritatively: `raw_diarization` overwritten (6 ASR segments re-attributed to
  DiariZen speakers) + **VFTE matched a voiceprint** → `resolved_speakers: {'1': {voiceprint_id: vp_01f3a13347ec4615}}`.
- Enrich → summary generated (after the LLM fix below).

**Problem hit + fixed — stale LLM endpoint (NOT a queue issue):** insights showed "LLM was unreachable"
and the page stuck on "post-processing" (the UI computes `processing = !summary`, so a failed enrich masks
a completed diarization). Root cause: Conclave's `redpill_base_url` default `https://api.red-pill.ai/v1`
(hyphen) returns **502 every call**; the live host is `https://api.redpill.ai/v1` (no hyphen, 200). Fixed
for the test via `CONCLAVE_REDPILL_BASE_URL=https://api.redpill.ai/v1` (env override) → recreate conclave-api
→ re-enrich → `enrichment_status=ok`, summary generated. **Prod must set this** (captured in TASK-33 §5a #3).

**What this run did NOT cover (gaps → TASK-33 §5a):**
- Transport was the **dev path** (worker direct-Redis over a **reverse SSH tunnel**), NOT the prod
  **HTTP-fronted claim/heartbeat** queue (still unbuilt — TASK-33 §3a).
- `CONCLAVE_JOBS_QUEUE` was **OFF** → enrich/regen/KB ran **in-process** (no retry), only the diarize queue
  was exercised live; the `conclave_jobs` worker is unit-tested only.
- **Live durability** (kill worker mid-job → XAUTOCLAIM reclaim → complete) was **not** exercised this
  session — covered by unit + mutation tests, not a live outage.

**Verdict:** Task #16 diarize+identity queue path validated end-to-end against real DiariZen on the 3090.

## Run record

### 2026-06-29 — Step 1 ✅ rsync
`rsync -az` (excl `.venv*`/`__pycache__`/`.pytest_cache`/`.git`) from the feat/jobs-and-queuing worktree →
`~/capture-diarization/`. **64 files / ~649 KB transferred.** Verified on box: `worker.py`,
`diarization/jobqueue.py`, `diarization/diarizen_engine.py`, `tests/fixtures/speakers/spkA_1.wav` all present.

### 2026-06-29 — Step 2 ✅ deps
`~/diarizen/.venv/bin/pip install redis fakeredis` → `redis 8.0.1` + fakeredis. Verify:
`import redis, fakeredis, torch, diarizen` OK, **`cuda True`**. (Engine venv reused — torch/DiariZen untouched.)

### 2026-06-29 — Step 3a ✅ GPU smoke (PASS)
Ran a fixture clip through the **real `worker.process_job`** with `build_diarizer()` (real DiariZen) on the
3090; `fetch`/`post` stubbed; `CAPTURE_DIARIZER=diarizen CAPTURE_DIARIZEN_DEVICE=auto HF_HUB_OFFLINE=1`.
DiariZen loaded its config (wavlm_large + VBxClustering) + the wespeaker embedder from the **pre-cached HF
weights** (`~/.cache/huggingface/...wespeaker-voxceleb-resnet34-LM`) — offline, no download.

| signal | observed | expected |
|---|---|---|
| `result` | `done` | done |
| `job status` (hash) | `done` | done |
| `pending` | `0` | 0 (acked) |
| `authoritative` (echoed to callback) | `True` | True |
| `segments` | `[{"start":0.013,"end":4.073,"local_speaker":"0"}]` | non-empty, **identity-free** (no voiceprint_id/name) |
| elapsed (incl. model load) | **6.5 s** | — |

**PASS.** The GPU-dependent half of Task #16 (worker → real DiariZen → segments → job done/ack) is
validated on the RTX 3090. GPU `take`/`release` clean. Note: a harmless `bash: -c: option requires an
argument` line printed before the run (from the login-shell wrapper) — did not affect execution.
