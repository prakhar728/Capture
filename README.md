# capture — stateless meeting-capture + acoustic-diarization microservice

**Conclave's private capture engine.** capture turns meeting audio — from an online bot *or* an
in-person room mic — into speaker-attributed, transcribed segments and **streams everything out**. It
runs **acoustic** diarization (diart live + DiariZen post), transcribes each speaker span via an
external ASR (NEAR Whisper), and publishes to Redis for Conclave to ingest. It persists **nothing** of
its own and **holds no voiceprints** — that statelessness is what makes its GPU box disposable and
swappable. GitHub remote: `conclave-sync`.

> **One-line mental model.** capture answers *"who (locally) spoke when, and what did they say"* —
> `{start, end, text, local_speaker}`. It never answers *"who is local_speaker 2"* (that's identity,
> owned by **VFTE/FPM**), and it never stores or orchestrates anything (that's **Conclave**). This is
> the "Recato/capture owns all diarization, VFTE owns identity only" half of the 2026-06-17 product
> split, made real by the 2026-06-26 diarization migration.

The repo has **two capture paths** that emit the **same** Redis wire format so Conclave consumes both
unchanged:

| Path | Source | Diarization | Lives in |
|---|---|---|---|
| **In-person / post** (flagship, this README) | one mixed room mic, or a finished recording | **acoustic ML** (diart + DiariZen) | `services/diarization/` |
| **Online meeting** (bot) | Meet / Teams / Zoom, per-participant streams | **structural** (platform DOM streams, no ML) | `services/recato-bot/` + `services/runtime-api/` |

This README leads with the **diarization service** (`services/diarization/`) — the live-validated,
2026-06-27-merged centerpiece. The online-bot half is summarized in
[The online-meeting path](#the-online-meeting-path-recato-bot--runtime-api).

---

## Contents
- [Where capture sits (the 3-repo system)](#where-capture-sits-the-3-repo-system)
- [The flagship in-person pipeline](#the-flagship-in-person-pipeline)
- [The two engines + the stateless contract](#the-two-engines--the-stateless-contract)
- [Architecture & key modules](#architecture--key-modules)
- [API surface](#api-surface)
- [In-person orchestration (P2/P3)](#in-person-orchestration-p2p3)
- [Configuration (`CAPTURE_*`)](#configuration-capture_)
- [Run & deploy](#run--deploy)
- [Test](#test)
- [Status](#status)
- [The online-meeting path (recato-bot + runtime-api)](#the-online-meeting-path-recato-bot--runtime-api)
- [Reference docs](#reference-docs)

---

## Where capture sits (the 3-repo system)
A 3-repo system for **confidential team-meeting intelligence** with in-person diarization + voice
identity, validated **live end-to-end on 2026-06-27** (all merged to `main` + pushed).

| Repo | Role | Holds state? |
|---|---|---|
| **Conclave** (`conclave-shape-rotator`) | the product: orchestration, persistence, enrichment/KB, ASR∥diarization **merge**, the in-person **finalize** | yes (its own TEE) |
| **capture** (THIS repo, `conclave-sync`; service at `services/diarization/`) | the diarization + ASR microservice: diart (live/CPU) + DiariZen (post/GPU) acoustic diarization, in-person browser-mic ingress, NEAR Whisper ASR per span | **no — stateless** |
| **VFTE / FPM** (`VFTE`) | identity-only voiceprint layer: `POST /v1/identify-spans` maps `local_speaker` → a known person | yes (the voiceprint store) |

The boundary is **load-bearing and must not blur**:

- **capture** = transcription + diarization (including the DiariZen cross-window CAM++ **linker**).
- **VFTE** = identity (embed → match the persistent voiceprint store → tag), plus consent.
- **Conclave** = orchestration, persistence, the `[speaker] text` merge, KB.

capture emits the **left half** of the old fused segment — `{start, end, local_speaker}` (plus `text`
on the in-person path). `voiceprint_id / name / decision / confidence` are VFTE's and are added
downstream. A `local_speaker` is an **engine-local cluster label** (`speaker0`, or a stitched `g0/g1`
from the windowed linker): stable **within** one session, never stable across sessions, never a
`voiceprint_id`.

## The flagship in-person pipeline
The end-to-end path that was validated live (capture's role in **bold**):

```
1. User clicks Record in Conclave
2.   → browser mic ──int16 PCM 16kHz over WS──▶ capture  POST-handshake on /v1/inperson/stream
3.   → capture diarizes live (diart) + transcribes each speaker span (NEAR Whisper)
4.     and publishes {start,end,text,speaker:local_speaker} to Redis `transcription_segments`
5.   → Conclave's consumer ingests + displays segments live
6. User clicks Stop  (empty WS frame = meeting-end)
7.   → capture uploads the buffered recording to Conclave's audio-chunk endpoint
8.   → capture fires Conclave's meeting-completed webhook
9. Conclave finalizes:
10.  → POSTs the recording back to capture's DiariZen /v1/diarize  (GPU post engine, authoritative)
11.  → sends spans to VFTE  → identity per local_speaker  → persist + KB
```

Steps **2–4, 7–8, 10** are capture. capture publishes the *provisional* live diarization immediately
(diart) and the *authoritative* re-diarization at finalize (DiariZen, ~2× more accurate). capture
**never identifies** — VFTE names `local_speaker` downstream.

## The two engines + the stateless contract
One codebase, **two engines that pin incompatible torch** and therefore **must live in separate
images/venvs** (never one process). The engine is chosen by the `CAPTURE_DIARIZER` env var
(`diarization/factory.py`), with a lazy import so the core service stays torch-free.

| `CAPTURE_DIARIZER` | Engine | Role | torch | venv / reqs | Device |
|---|---|---|---|---|---|
| `diart` *(default)* | diart streaming `SpeakerDiarization` | **live**, incremental, provisional | **2.2.2** | `requirements-diart.txt` | CPU |
| `diarizen` | DiariZen WavLM + VBx (batch) | **post**, authoritative | **2.1.1** | `requirements-diarizen.txt` | GPU |
| `remote` | torch-free caller that forwards audio to a standalone `diarizen` box | post, calls `POST /diarize` | — | core only | — |

Key properties:

- **Two-phase by design.** Measured DER: diart **0.190**, DiariZen **0.088** (~2.1× more accurate) on
  the same clip+gold. So: live = diart (fast, provisional) → post = DiariZen (authoritative
  re-diarization). The accuracy gap that motivates the handoff is a measured number, not an assumption.
- **`remote` is the GPU-portability mechanism.** A torch-free box can run `CAPTURE_DIARIZER=remote` and
  forward to a GPU DiariZen box via `CAPTURE_DIARIZER_URL`. **Swapping GPUs = repoint one URL** — no
  caller code change, no data migration (the box is stateless).
- **Stateless = swappable.** The GPU box holds no voiceprints and no store, so it's disposable. It
  exposes `/attestation` (TDX quote, no sealed key) so Conclave can verify the enclave before routing
  audio to it.
- **DiariZen weights are CC-BY-NC (non-commercial) → eval/dev only.** Swap the engine before charging
  commercially. diart + DiariZen **code** is MIT; only the DiariZen **weights** are NC.

## Architecture & key modules
All paths below are under `services/diarization/`. The **`diarization/` package is torch-free to
import** — each engine's heavy stack is imported lazily, only when that engine is built.

```
services/diarization/
  service.py            # FastAPI surface (the only entrypoint) — see API surface below
  diarization/          # the engine package (torch-free import)
    base.py             # StreamingDiarizer ABC + Segment{start,end,local_speaker} dataclass
    diart_engine.py     # diart live adapter: drives diart in PULL mode, stitches spans
    diarizen_engine.py  # DiariZen batch + windowing + ephemeral CAM++ linker (g0,g1,…)
    remote_engine.py    # forwards buffered audio to a standalone diarizen box (POST /diarize)
    mock.py             # deterministic test diarizer (no torch)
    factory.py          # CAPTURE_DIARIZER → engine; missing venv → clean DiarizerUnavailable
    diarize_only.py     # THE SEAM: drive diarizer → {start,end,local_speaker}, NO identity
    config.py           # all CAPTURE_* env vars (diarization knobs only; no identity/store)
    asr.py              # NearWhisperTranscriber — POST a span to OpenAI-compatible /v1/audio/transcriptions
    inperson.py         # InPersonSession — diarize → per-span ASR → publish; buffers the recording
    publisher.py        # RedisPublisher — XADD the online-shaped payload to `transcription_segments`
    audio.py            # decode_to_mono (shells out to ffmpeg for non-wav)
    linker_math.py      # linker centroid math + cosine-tier classify (store/consent removed)
    embed/              # pure-numpy fbank + ONNX CAM++ embedder (linker only)
    enclave.py          # TDX attestation quote (stateless — quote only, no sealed key)
  clients/
    inperson_mic.html   # in-person single-mic test client (AudioWorklet 16kHz → WS)
    live_mic.html, diart_stream_client.py   # /v1/diarize/stream test clients
  deploy/
    Dockerfile.gpu      # DiariZen GPU image (CUDA 12.1, torch 2.1.1 cu121, model baked)
    Dockerfile.diart    # diart CPU image (torch 2.2.2, gated segmentation-3.0 baked)
    GPU-SETUP.md        # copy-paste runbook to stand up a fresh GPU box
    setup_gpu_box.sh, run_gpu_service.sh   # idempotent box setup + start scripts
  tools/                # eval_diart.py, eval_diarizen.py, eval_batch.py, diart_vs_diarizen_compare.py
  scripts/              # gpu_validate_p1.sh, prefetch_*_model.py, setup_diart_venv.sh
  tests/                # 94 tests (contract, windowing, linker, factory, seam, service, asr, inperson)
  models/campplus.onnx  # CAM++ linker weights (gitignored; fetched/baked at build)
  pyproject.toml        # core (torch-free) deps + pytest config
```

### The seam: `diarize_only.py` (identity sliced off)
In the donor (FPM/VFTE) a fused `postpass.py` ran diarize→identify and emitted a 7-field shape with
`voiceprint_id/name/decision/confidence`. `diarize_only.py` is what that becomes once diarization moved
to capture: it drives the **diarizer alone** and emits **exactly three fields** —
`{start, end, local_speaker}`. There is no `SessionIdentifier`, no store, no identity embedder.
`tests/test_diarize_only.py` locks this: any leak of an identity field, or any import of a
store/consent/identity layer, fails the suite.

### Two CAM++ roles travel separately (the linker ≠ identity)
The DiariZen windowed path uses a CAM++ embedder as an **ephemeral cross-window linker** — it stitches a
long meeting's per-window speaker labels into stable `g0, g1, …` ids **in memory, with no store**
(`diarizen_engine.py::_EphemeralSpeakerLinker`, math in `linker_math.py`, weights `models/campplus.onnx`).
That is **not identity**: it never reads or writes any voiceprint store. Identity-matching the persistent
store is VFTE's job — with the *same* CAM++ model. Same model, two jobs, two services.

### Windowing (long-meeting safety)
A one-pass DiariZen decode buffers the whole clip, so peak memory grows with length (would OOM a GPU on
long clips). When chunking is on (`CAPTURE_DIARIZE_CHUNK_SEC > 0`, or auto past
`CAPTURE_DIARIZEN_MAX_CLIP_SEC`), `finish()` decodes in non-overlapping windows, freeing each before the
next — peak memory bounded to one window — and the linker stitches per-window labels back into stable
global ids. Output contract is unchanged: one `{start,end,local_speaker}` list over the full clip.

## API surface
From `service.py`. Default port **8086**. POST auth is a constant-time bearer-token check against
`CAPTURE_DIARIZE_TOKEN`; WS auth accepts the same token via the `Authorization: Bearer` header **or**
`?token=` (browsers can't set WS headers). A deployment normally plays ONE role (a CPU diart box serving
the WS, or a GPU diarizen box serving POST), but every surface works with whatever engine is configured.

| Method | Path | Auth | Description |
|---|---|---|---|
| `POST` | `/v1/diarize` *(alias `/diarize`)* | Bearer | One mixed recording (`file` multipart + optional `workspace` form) → diarized segments. **Heartbeat NDJSON**: a blank `\n` every few seconds while the engine runs in a worker thread (keeps a TEE gateway from dropping the minutes-long call as idle), then **one final JSON line** `{segments:[{start,end,local_speaker}], sample_rate, duration_sec, elapsed_sec}` (or `{error, detail}`). The **authoritative post path** and the target of the meeting-end handoff; the `remote` engine speaks exactly this shape. |
| `WS` | `/v1/diarize/stream` | Bearer/`?token=` | Live incremental diarization. int16 PCM mono 16 kHz frames in; each segment is one JSON message as the engine emits it; an **empty binary frame (or disconnect) = meeting-end** → flush tail + final `{"type":"transcript",…}`, fire the post-pass handoff, close. The live (diart) path. |
| `WS` | `/v1/inperson/stream?uid=&workspace=&token=` | Bearer/`?token=` | The flagship in-person path — see [In-person orchestration](#in-person-orchestration-p2p3). |
| `GET` | `/health` | none | `{status, engine, version}`. |
| `GET` | `/attestation?nonce=` | none | `{quote, engine}` — TDX quote (stub `stub_attestation_quote_not_in_tee` outside a TEE). |
| `GET` | `/inperson` | none | Serves `clients/inperson_mic.html` (human-testing surface; re-read per request for live edits). |

The heartbeat cadence is `CAPTURE_DIARIZE_HEARTBEAT_SEC` (default 8s; must be under the gateway idle
timeout). The POST path reuses **one** batch diarizer behind a lock (its shared buffer must not
interleave); the model loads lazily on first use.

## In-person orchestration (P2/P3)
`clients/inperson_mic.html` → `WS /v1/inperson/stream` → `diarization/inperson.py` (`InPersonSession`).
One person opens one mic and streams the room. The session mirrors the online bot's model (per-speaker
audio → ASR → speaker-attributed segment), except the speaker split is **acoustic** (the diarizer)
instead of structural (platform DOM streams).

**WS contract.** The browser captures mic audio in an **AudioWorklet** at **16 kHz mono int16**, sends
**binary frames (~0.5 s)**; an **empty binary frame = meeting-end**. The endpoint **accepts the socket
first**, *then* loads the diarizer model (building the diart pipeline is seconds-long and blocking;
doing it before `accept()` times the browser out).

**Per frame** (`InPersonSession.feed`, run off the event loop in a threadpool because ASR blocks):
1. diart finalizes diarization spans for the frame;
2. each span ≥ 0.4 s → slice its (clean, single-speaker) audio → **NEAR Whisper** ASR → text;
3. publish `{start, end, text, speaker:<local_speaker>, completed:true}` to Redis
   `transcription_segments` (same payload shape the online bot uses, so Conclave's existing
   `connectors/capture/consumer.py` ingests it unchanged).

**At meeting-end** the session: (a) uploads the buffered recording to Conclave's
`POST /api/capture/audio-chunk` (`file` + `metadata` JSON + `chunk_seq=0` + `is_final=true`) so Conclave
owns the audio + the identify embed; (b) fires Conclave's **meeting-completed webhook**
(`event_type:"meeting.completed"`, `platform:"inperson"`) so Conclave finalizes — online meetings get
this from the bot, in-person has no bot; (c) fires the authoritative DiariZen post-pass handoff
(`CAPTURE_POSTPASS_URL`, fire-and-forget so the socket closes immediately).

Relevant config: `CAPTURE_REDIS_URL`, `CAPTURE_SEGMENT_STREAM`, `CAPTURE_CONCLAVE_AUDIO_CHUNK_URL`
(+`_TOKEN`), `CAPTURE_CONCLAVE_WEBHOOK_URL`, `CAPTURE_TRANSCRIPTION_SERVICE_URL`/`_TOKEN`/`MODEL`,
`CAPTURE_DIARIZE_TOKEN`. Full design + open points: `services/diarization/INPERSON-DESIGN.md`.

## Configuration (`CAPTURE_*`)
All from `diarization/config.py` (a local `.env` next to the package is auto-loaded if present; real env
vars win). Attribute names match the donor `FPM_*` config so the ported engine code is byte-identical;
only the env-key prefix changed to `CAPTURE_*`. **The defaults are the validated production operating
point — changing one diverges from the validated engine.**

**Engine selection & auth**
| Var | Default | Meaning |
|---|---|---|
| `CAPTURE_DIARIZER` | `diart` | `diart` \| `diarizen` \| `remote` |
| `CAPTURE_DIARIZE_TOKEN` | _(empty)_ | Bearer token for POST + WS (also the `remote` caller's token). Empty ⇒ POST returns 503. |
| `CAPTURE_DIARIZE_HEARTBEAT_SEC` | `8` | NDJSON heartbeat cadence on `/v1/diarize` |

**diart / DiariZen knobs**
| Var | Default | Meaning |
|---|---|---|
| `CAPTURE_DIARIZEN_DEVICE` | `auto` | `auto` \| `cpu` \| `cuda` |
| `CAPTURE_DIARIZEN_BATCH` | `1` | DiariZen seg/embed batch — the **VRAM↔speed lever** (1 ≈ 885 MB; do **not** raise — see below) |
| `CAPTURE_DIARIZEN_MAX_CLIP_SEC` | `1800` | clips longer than this (30 min) auto-chunk |
| `CAPTURE_DIARIZE_CHUNK_SEC` | `0` | window size; `0` = unchunked (most accurate) |
| `CAPTURE_DIARIZE_AUTOCHUNK_SEC` | `900` | window size used when auto-chunk fires (15 min) |
| `CAPTURE_DIARIZE_LINK_THRESH` | `0.45` | cross-window linker stitch floor |
| `CAPTURE_LINK_EMBED`, `CAPTURE_LINK_EMBED_DIM`, `CAPTURE_EMBED_WINDOW_SEC`, `CAPTURE_EMBED_HOP_SEC`, `CAPTURE_MATCH_*`, `CAPTURE_SCORE_*` | — | linker embedder + cosine-tier math |
| `CAPTURE_MODELS_DIR` | `./models` | where `campplus.onnx` lives |

**remote engine (GPU portability)**
| Var | Default | Meaning |
|---|---|---|
| `CAPTURE_DIARIZER_URL` | _(empty)_ | standalone DiariZen box URL (required for `remote`) |
| `CAPTURE_DIARIZER_TIMEOUT` | `600` | seconds |

**Meeting-end handoff (live box → authoritative post box)**
| Var | Meaning |
|---|---|
| `CAPTURE_POSTPASS_URL` / `CAPTURE_POSTPASS_TOKEN` | where the live box POSTs the recording at meeting-end (no-op if unset) |

**In-person ASR / publish / upload / finalize**
| Var | Default | Meaning |
|---|---|---|
| `CAPTURE_TRANSCRIPTION_SERVICE_URL` / `_TOKEN` / `CAPTURE_TRANSCRIPTION_MODEL` | — / — / `whisper-1` | NEAR Whisper (OpenAI-compatible) ASR |
| `CAPTURE_REDIS_URL` | `redis://localhost:6379/0` | stream Conclave consumes (falls back to `REDIS_URL`) |
| `CAPTURE_SEGMENT_STREAM` | `transcription_segments` | the stream name |
| `CAPTURE_CONCLAVE_AUDIO_CHUNK_URL` / `_TOKEN` | — | where the buffered recording is uploaded |
| `CAPTURE_CONCLAVE_WEBHOOK_URL` | — | Conclave's meeting-completed webhook |

**Operating point (do not drift).** DiariZen `batch=1` ⇒ **~885 MB VRAM, flat across clip length**, RTF
**~0.13–0.18** on a Tesla T4. Raising batch is a bad trade: 1→32 costs **15× VRAM (885 MB → 13.3 GB) for
a 7% speedup**, and 64 OOMs a 15 GB T4. batch=1's win is **density** (~15 concurrent workers per 15 GB
GPU). VRAM is governed by batch (flat with length); **windowing bounds RAM/compute** for long clips.
Sizing: DiariZen worker ≈ **2 GB VRAM + 4–8 GB RAM**; diart-live ≈ **1 GB RAM, CPU-only**. Full tables
incl. the batch sweep: `services/diarization/EVAL-RESULTS.md`.

## Run & deploy
The service is a single FastAPI app: `uvicorn service:app --port 8086`, with `CAPTURE_DIARIZER` + the
matching engine venv installed. **diart and DiariZen never share a venv** (incompatible torch).

**Local (torch-free core + engine venvs).** Core deps are torch-free (`pyproject.toml`); install a
heavy engine into its own venv via `requirements-diart.txt` (torch 2.2.2) or `requirements-diarizen.txt`
(torch 2.1.1). The typical local stack runs **diart as a container** + **DiariZen on a remote GPU via an
SSH tunnel** (Conclave points at `http://host.docker.internal:8086`).

**Build the images** (from `services/diarization/` as context):
```bash
# diart CPU image — needs the GATED pyannote/segmentation-3.0 (HF token with terms accepted)
sudo docker build -f deploy/Dockerfile.diart --secret id=hf_token,env=HF_TOKEN \
  -t capture/diarize-diart:local .

# DiariZen GPU image — model is PUBLIC (no token); CUDA 12.1 + torch 2.1.1 cu121 baked
sudo docker build -f deploy/Dockerfile.gpu -t capture/diarize-gpu:local .
sudo docker run -d --gpus all -p 8086:8086 -e CAPTURE_DIARIZE_TOKEN=<tok> capture/diarize-gpu:local
```

**Stand up a fresh GPU box** — the proven recipe (io.net Tesla T4, Ubuntu 22.04, Python 3.10) is
`deploy/GPU-SETUP.md` (~5 commands). Gotchas it bakes in: install `python3-venv` + `ffmpeg`; install
**torch 2.1.1 from the cu121 index**; install DiariZen **from source** (not on PyPI) + its vendored
`pyannote-audio` fork `--no-deps`; install the deps `--no-deps` skips (**`semver omegaconf rich
tensorboardX`** — the import dies on missing `semver`); re-pin `numpy==1.26.4`; the model
`BUT-FIT/diarizen-wavlm-large-s80-md` is **PUBLIC** (the `scripts/prefetch_diarizen_model.py` script is
**stale** — don't use it; setup warms the model via the engine directly). `deploy/run_gpu_service.sh`
starts it with `HF_HUB_OFFLINE=1` (model pre-cached → no runtime egress).

**Production topology.** diart (live, CPU) → a **Phala CVM** (TEE; stateless, attested). DiariZen
(post, GPU) → a **dedicated GPU**. Swapping the GPU = run the image on the new box + repoint
`CAPTURE_DIARIZER_URL` / `CAPTURE_POSTPASS_URL`; nothing in the app or compose changes (stateless box).

## Test
**94 tests** in `services/diarization/tests/`. The torch-free suite (contract, windowing, linker math,
factory, the diarize-only seam, service, ASR, in-person orchestration) needs only `numpy` + `pytest`;
the real-engine tests need the matching engine venv.
```bash
cd services/diarization
# torch-free unit + contract tests (core venv, no torch)
pytest tests/test_diarize_base.py tests/test_diarizen_engine.py tests/test_factory.py \
       tests/test_diarize_only.py tests/test_linker_math.py tests/test_inperson.py \
       tests/test_asr.py tests/test_service.py
# real diart engine (in the diart venv, models pre-cached offline)
.venv-diart/bin/pytest tests/test_diart_engine.py
```
`scripts/gpu_validate_p1.sh` is a proven on-GPU end-to-end setup+smoke; `tools/eval_*.py` produce the
recorded evals in `evals/` + `EVAL-RESULTS.md`.

## Status
**Validated live, end-to-end, merged to `main` 2026-06-27** (the in-person flagship: browser mic →
diart live → Conclave display → Stop → DiariZen post → VFTE identity). Measured on an io.net Tesla T4,
batch=1: DiariZen single-pass DER **8.8%** vs diart **19.0%**; ~885 MB VRAM (flat across clip length);
RTF **~0.13–0.18** (a 14-min meeting post-processes in ~1.9 min, a 32-min meeting in ~5.9 min, with
auto-chunk keeping VRAM bounded and accuracy intact — DER 9.1% windowed vs 8.8% single-pass). The diart
port reproduces the donor's DER **exactly** (0.190). DiariZen weights remain **CC-BY-NC → eval-only**; a
clean commercial engine is the open follow-up. Open design point: post-pass reconciliation (who applies
the authoritative relabel) is a Conclave P4 follow-up — see `INPERSON-DESIGN.md`.

---

## The online-meeting path (recato-bot + runtime-api)
The other half of the repo: the headless-browser bot that joins **online** meetings. It predates the
diarization service and does **structural** (non-ML) diarization — the platform pre-separates speakers
into per-participant streams, so the bot just labels them.

| Service | Role |
|---|---|
| `services/recato-bot` | Headless-browser bot. Joins Meet/Teams (Playwright) or Zoom (native SDK); captures **per-speaker** audio; structural diarization; Silero VAD; confirmation-based transcription buffer; publishes segments to Redis; streams audio to a configurable URL. ASR offloaded to NEAR Whisper. |
| `services/runtime-api` | Container orchestrator (FastAPI) — spawns/monitors bot containers via `ORCHESTRATOR_BACKEND` (`docker`\|`process`\|`kubernetes`), with idle management, lifecycle callbacks, profiles, and a TEE `/attestation` endpoint (`POST /containers`, `/profiles`, `/health`). |
| `redis` | Transient in-RAM stream buffer (`transcription_segments`, `speaker_events_relative`) + the bot-command pub/sub bus. **Not durable storage.** |

Both paths publish the **same** `transcription_segments` wire format (only the speaker-label *source*
differs: online = participant name from the DOM; in-person = `local_speaker` from acoustic
diarization), so Conclave's consumer ingests both unchanged. `services/{recato-bot,runtime-api}` are
copied **verbatim** from `Recato/services/...` (P0); statelessness is achieved by *how Conclave
launches them* (config/env), not by forking the bot internals — so internal references to `meeting-api`
/ `transcription-service` are **repointed** (ASR → NEAR Whisper, callbacks/uploads → Conclave), not run
locally. Full detail: `services/recato-bot/README.md` and `services/runtime-api/README.md`.

Root-level helpers for the online path: `docker-compose.yml` (redis + runtime-api), `Makefile`
(`make build/up/down/logs`), `deploy/dstack/` (TEE deploy with a sealed warmed-Google-profile volume),
`deploy/compose/`, `.env.example`, `VERSION` (`0.1.0-p0`).

## Reference docs
- `services/diarization/README.md` — the service's internals deep-dive + the boundary contract.
- `services/diarization/deploy/GPU-SETUP.md` — fresh-GPU-box copy-paste runbook (every gotcha).
- `services/diarization/INPERSON-DESIGN.md` — the locked in-person design (P2–P5) + open points.
- `services/diarization/EVAL-RESULTS.md` — recorded GPU evals (DER, VRAM, RTF, batch sweep).
- `services/diarization/DEPLOY-HANDOFF-PROMPT.md` — the GPU-deploy-harness build handoff.
- Monorepo root (`shape-rotator-all/`): `DIARIZATION-MIGRATION.md` (migration framing),
  `BUILD-LOG-diarization-deployment.md`, `TROUBLESHOOTING-inperson.md`.
- `services/{recato-bot,runtime-api}/README.md` — the online-meeting bot path.
