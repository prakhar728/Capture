# Handoff prompt — build the GPU deployment harness for DiariZen diarization

> Copy everything below the line into a fresh chat. It is self-contained.

---

## Your mission
Build a **portable GPU deployment harness** for the **DiariZen** diarization engine and prepare the
codebase for deployment. The core property: **swapping to a new GPU host must be a near-zero-change
operation** — same container image on the new box + change one env var at the caller. Do **DiariZen
first** (the GPU post engine); the diart (CPU live) variant comes second.

**Before you build anything, VERIFY the current state** (the person handing this off believes the GPU
deploy harness does NOT exist yet — confirm it): check `capture/services/diarization/deploy/` (likely
absent), `git log` on branch `feat/acoustic-diarization`, and whether any `Dockerfile.gpu` / build has
been created. Report what you find before and after.

## Where you are
Monorepo-of-worktrees root: `/Users/prakharojha/Desktop/me/personal/shape-rotator-all/`. Work in the
worktree **`capture-acoustic-diarization`** on branch **`feat/acoustic-diarization`**. **Do NOT merge to
capture `main`.** Commit atomically. Read `DIARIZATION-MIGRATION.md` (root) and
`capture/services/diarization/INPERSON-DESIGN.md` for full migration context.

## What this service is (the thing you're deploying)
`capture/services/diarization/` — a clean, stateless Python package that does acoustic diarization and
emits `{start, end, local_speaker}` ONLY (no identity — that's VFTE's job; this box holds no
voiceprints, which is exactly what makes it disposable/swappable).
- `diarization/` — engine package: `base, diart_engine, diarizen_engine, remote_engine, mock,
  linker_math, embed/, factory, config, diarize_only, inperson, asr, publisher, enclave`.
- `service.py` — FastAPI surface: `POST /v1/diarize` (+ alias `/diarize`) NDJSON heartbeats →
  `{segments:[{start,end,local_speaker}], …}`; `WS /v1/diarize/stream` (live); `WS /v1/inperson/stream`;
  `GET /health`, `/attestation`, `/inperson`.
- `requirements.txt` (core, **torch-free**), `requirements-diart.txt` (torch 2.2.2), `requirements-diarizen.txt`
  (torch 2.1.1) — **the two engines pin incompatible torch and MUST live in separate images/venvs.**
- `models/campplus.onnx` — the CAM++ **linker** embedder (gitignored; needed by the DiariZen windowed
  path). `scripts/gpu_validate_p1.sh` — a PROVEN end-to-end setup+smoke recipe. `tools/eval_*.py`,
  `EVAL-RESULTS.md` — recorded GPU evals.
- Engine selected by env `CAPTURE_DIARIZER=diart|diarizen|remote`.

## The portability mechanism (already designed — preserve it)
`diarization/remote_engine.py` + `CAPTURE_DIARIZER_URL` + `CAPTURE_DIARIZE_TOKEN`: a torch-free caller
forwards audio to a remote GPU diarize box over `POST /diarize`. **Swapping GPUs = deploy the same image
on the new box + repoint `CAPTURE_DIARIZER_URL`.** No caller code change, no data migration (stateless).
Your harness must keep this contract front-and-center.

## Reference that EXISTS (starting point, NOT the target)
`FPM-diarizen-prod/deploy/diarize-service/` has a working standalone diarize service:
`Dockerfile` (**CPU-only**, `python:3.11-slim`, CPU torch wheels, Phala/dstack-TEE oriented, bound to the
OLD `fpm/` layout), `service.py`, `build.sh`, `deploy.sh`, `redeploy.sh`, `docker-compose.yml`,
`DEPLOY-ENGINE.md`, `README.md`. **Reuse its DiariZen-from-source recipe and structure, but your target is
GPU + capture's package layout, provider-agnostic.**

## The DiariZen install recipe — PROVEN on a real GPU (io.net Tesla T4, 2026-06-26)
DiariZen is **not on PyPI**. The exact, verified recipe (mirrors `scripts/gpu_validate_p1.sh` + the donor
Dockerfile):
1. **GPU base:** CUDA 12.1 base image (e.g. `nvidia/cuda:12.1.1-runtime-ubuntu22.04` or a pytorch/cuda
   base) + Python 3.10/3.11. Install **torch 2.1.1 + torchaudio 2.1.1 from the cu121 index**
   (`--index-url https://download.pytorch.org/whl/cu121`) — the donor used the **cpu** index; you need
   **cu121** so WavLM/segmentation run on the GPU.
2. `pip install -r requirements-diarizen.txt` (the torch-2.1.1 pin-set + pyannote stack).
3. `git clone --depth 1 https://github.com/BUTSpeechFIT/DiariZen` → `pip install -e ./pyannote-audio
   --no-deps` → `pip install -e . --no-deps`.
4. Extra deps `--no-deps` skips: `semver omegaconf rich tensorboardX`. Then re-pin `numpy==1.26.4`.
5. `apt-get install ffmpeg` (for non-wav decode; `diarization/audio.py` shells out to it).
6. Model `BUT-FIT/diarizen-wavlm-large-s80-md` is **PUBLIC (no HF token)**. The pipeline ALSO pulls a
   second embedding model on first load — so the **first load must be ONLINE** (`offline=False`). Bake
   BOTH into the image's HF cache at build, then set `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` for runtime.
7. Set `CAPTURE_DIARIZER=diarizen`, `CAPTURE_DIARIZEN_DEVICE=cuda` (or `auto`), `CAPTURE_DIARIZE_TOKEN`.
- **diart (CPU live) variant — SECOND:** separate image, torch 2.2.2 (`requirements-diart.txt`), needs the
  **gated** `pyannote/segmentation-3.0` (HF token build-secret + the token's account must have accepted
  the model terms) + ungated wespeaker. `matplotlib<3.9` pin is load-bearing.

## Measured resource footprint (for container resource requests) — Tesla T4, batch=1
| Condition | VRAM | Peak RAM | Wall-clock | RTF |
|---|---|---|---|---|
| 14-min meeting (single-pass) | 885 MB | 2.6 GB | 112 s (~1.9 min) | 0.13 |
| 32-min meeting (auto-chunk) | 885 MB | 3.0 GB | 355 s (~5.9 min) | 0.18 |
| diart live (CPU) | — | ~0.9 GB | — | 0.25 |

Key facts: **VRAM is governed by `CAPTURE_DIARIZEN_BATCH` (default 1 → 885 MB, FLAT across clip length),
NOT by windowing.** Windowing (`CAPTURE_DIARIZE_CHUNK_SEC` / auto-chunk past `CAPTURE_DIARIZEN_MAX_CLIP_SEC`)
bounds **RAM/compute** for long clips. See `EVAL-RESULTS.md` for the full table incl. a batch-size sweep.
**Sizing:** DiariZen worker ≈ **2 GB VRAM + 4–8 GB RAM**; diart-live ≈ **1 GB RAM, CPU-only**.
⚠️ Single-pass RAM grows with length — for small GPUs keep `CAPTURE_DIARIZEN_MAX_CLIP_SEC` low so long
meetings auto-chunk.

## Your tasks
1. **Verify** current state (see top) — report whether a GPU Dockerfile/harness exists (expected: no).
2. **Build `capture/services/diarization/deploy/`:**
   - `Dockerfile.gpu` — CUDA base + cu121 torch + the recipe above, targeting **capture's package layout**
     (`COPY diarization/ service.py requirements-diarizen.txt models/campplus.onnx`), model baked offline.
   - `Dockerfile.diart` (or build-arg variant) — the CPU live engine (do second; needs the gated model).
   - `docker-compose.gpu.yml` with resource requests from the sizing above.
   - A **provider-agnostic runbook** (`DEPLOY.md`): "deploy DiariZen on ANY GPU host in N commands"
     (`docker run --gpus all -e CAPTURE_DIARIZE_TOKEN=… <image>`), and how the caller repoints
     `CAPTURE_DIARIZER_URL`. State explicitly that GPU-swap = run image + change that one var.
3. **Verify the build:** actually `docker buildx build --platform linux/amd64` the GPU image and confirm
   it builds. If a GPU host is available, run the in-container smoke (engine loads + diarizes a fixture —
   reuse `scripts/gpu_validate_p1.sh` logic). Capture the output.
4. **Preserve the stateless + remote-URL contract** and the two-engine separation. Don't break `service.py`
   or the engine package — the harness wraps them.

## Discipline / gotchas
- Branch `feat/acoustic-diarization`, never merge to main; commit atomically.
- Model + DiariZen weights are **gitignored** — fetch/bake at build, never commit.
- **DiariZen weights are CC-BY-NC (non-commercial) → eval-only.** Note this in the Dockerfile/runbook;
  swap the engine before charging commercially.
- The io.net run already PROVED the recipe end-to-end (885 MB VRAM, ran clean on a T4) — your Dockerfile
  must reproduce exactly that, just baked into an image.

## Deliverable
A `deploy/` dir under `capture/services/diarization/` with a working, GPU-portable DiariZen container +
runbook, the build verified (with output), committed on `feat/acoustic-diarization`, plus a short report:
what existed before, what you built, build-verification output, and the concrete steps to stand it up on
a brand-new GPU host.
