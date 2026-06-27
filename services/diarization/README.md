# capture/services/diarization — acoustic diarization (identity-free)

capture's **acoustic** diarizer + in-person ASR microservice. It answers *"who (locally) spoke when"*
— `{start, end, local_speaker}` — and, on the in-person path, *"and what did they say"* — adding
`text` via an external ASR. It does **nothing else**: no identity (VFTE matches `local_speaker` → a
known person downstream), no persistence, no orchestration (Conclave's). It holds **no voiceprints and
no store**, which is exactly what makes its GPU box disposable and swappable.

> **Why this exists.** The online `recato-bot` does only *structural* diarization — the meeting platform
> pre-separates speakers into per-participant streams, so the bot just labels them. That breaks for a
> single mixed mic (an in-person room), where speakers are acoustically tangled in one channel. This
> service is the **acoustic ML** path for that case, ported from the validated diart + DiariZen engines
> in `FPM-diarizen-prod @ feat/diarization-buildout` (03546ff), with the identity layer removed.

For the full system picture (the 3-repo split, the flagship in-person pipeline, deploy, config tables,
operating point), see the repo root `../../README.md`. This doc is the **service internals** reference.

## The boundary (load-bearing — do not blur)
| Owns | Layer |
|---|---|
| **transcription + diarization** (incl. the DiariZen cross-window CAM++ **linker**) | **capture** (here) |
| **identity**: CAM++ embed → **match/search** the voiceprint store → **tag** speakers; consent | **VFTE / FPM** |
| orchestration, persistence, ASR∥diarization **merge** (`[speaker] text`), KB | **Conclave** |

This service emits the **left half** of the old fused segment — `{start, end, local_speaker}` only (the
in-person path adds `text`). `voiceprint_id / name / decision / confidence` are VFTE's, added
downstream. A `local_speaker` is an engine-local cluster label (`speaker0`, or a stitched `g0/g1` from
the windowed linker): **stable within a session, never across sessions, never a `voiceprint_id`**.

The seam that drops identity is `diarization/diarize_only.py` — it replaces the donor's identity-fused
`postpass.py`, drives the **diarizer alone**, and serializes exactly three fields.
`tests/test_diarize_only.py` locks this: any leak of an identity field, or any import of a
store/consent/identity layer, fails the suite.

### Two CAM++ roles travel separately (R4)
The DiariZen windowed path uses a CAM++ embedder as an **ephemeral cross-window linker** — it stitches a
long meeting's per-window speaker labels into stable `g0, g1, …` ids **in memory, no store**
(`diarization/diarizen_engine.py::_EphemeralSpeakerLinker`, math in `diarization/linker_math.py`,
weights `models/campplus.onnx`). That is **not identity**: it never reads or writes any voiceprint
store. Identity-matching the persistent store is VFTE's job, with the *same* CAM++ model — same model,
two jobs, two services.

## Engines (one codebase, two incompatible venvs)
`CAPTURE_DIARIZER` selects the engine (`diarization/factory.py`, lazy import → core stays torch-free):

| `CAPTURE_DIARIZER` | Engine | Role | torch | venv | DER (measured) |
|---|---|---|---|---|---|
| `diart` *(default)* | diart streaming `SpeakerDiarization` | **live**, incremental, CPU | 2.2.2 | `requirements-diart.txt` | 0.190 |
| `diarizen` | DiariZen WavLM + VBx (batch) | **post**, authoritative, GPU | 2.1.1 | `requirements-diarizen.txt` | 0.088 |
| `remote` | torch-free caller forwarding to a standalone `diarizen` box | post, calls `POST /diarize` | — | core only | — |

diart (2.2.2) and DiariZen (2.1.1) pin **incompatible** torch — never one process; each lives in its
own venv/image. A missing engine venv surfaces as a clean `DiarizerUnavailable`, not a 500. The
live→post **handoff** (meeting-end → POST the recording to the authoritative box) targets
`CAPTURE_POSTPASS_URL`; the `remote` engine forwards to `CAPTURE_DIARIZER_URL` — **swapping GPUs =
repoint that URL** (the box is stateless). **DiariZen weights are CC-BY-NC → eval-only**; the code is
MIT.

### The `StreamingDiarizer` contract (`base.py`)
```
start(workspace_id)            begin a session; reset per-session state
feed(chunk, sr) -> [Segment]   push ~0.5–2 s of audio; return segments *finalized by this chunk* (may be [])
finish()        -> [Segment]   flush any trailing segments at stream end
```
`Segment` is a frozen `{start, end, local_speaker}` dataclass — never an embedding, voiceprint id, or
text. Incremental engines (diart) emit during `feed()`; batch engines (DiariZen, remote) buffer in
`feed()` and emit everything at `finish()` — both satisfy the contract.

- **`diart_engine.py`** drives diart in **PULL mode**: it rebuilds diart's exact rx operator chain on a
  `Subject` it pushes into (so it inherits diart's windowing/latency verbatim, runs synchronously),
  stitches contiguous same-label fragments into spans (`MERGE_GAP_SEC=0.6`, chop long turns at
  `MAX_SPAN_SEC=10`), and finalizes a span once the speaker has gone quiet. Models load from the local
  HF cache with `HF_HUB_OFFLINE=1` — no runtime egress. Segmentation = gated `pyannote/segmentation-3.0`,
  embedding = ungated `pyannote/wespeaker-voxceleb-resnet34-LM` (diart-internal scissors only).
- **`diarizen_engine.py`** is batch WavLM + VBx: accumulate in `feed()`, decode in `finish()`. Windowing
  (`CAPTURE_DIARIZE_CHUNK_SEC > 0`, or auto past `CAPTURE_DIARIZEN_MAX_CLIP_SEC`) decodes non-overlapping
  windows, frees each before the next (peak memory bounded to one window), and the ephemeral CAM++ linker
  stitches per-window labels into stable `g*` ids. Output contract unchanged.
- **`remote_engine.py`** buffers audio, then one `POST /diarize` round-trip in `finish()`; it streams
  the NDJSON response and keeps the last non-blank line. Keeps the caller torch-free.
- **`mock.py`** is a deterministic, torch-free test diarizer.

## Layout
```
services/diarization/
  service.py            # FastAPI surface — the only entrypoint (see API surface below)
  diarization/          # the package (torch-free to import)
    base.py             # StreamingDiarizer ABC + Segment{start,end,local_speaker}
    diart_engine.py     # diart live adapter (PULL-mode rx chain + span stitching)
    diarizen_engine.py  # DiariZen batch + windowing + ephemeral CAM++ linker
    remote_engine.py    # forwards buffered audio to a standalone diarizen box
    mock.py             # deterministic test diarizer
    factory.py          # CAPTURE_DIARIZER → engine; missing venv → DiarizerUnavailable
    diarize_only.py     # THE SEAM: drive diarizer → {start,end,local_speaker}, no identity
    config.py           # all CAPTURE_* knobs (diarization only; no identity/store)
    asr.py              # NearWhisperTranscriber — POST a span to OpenAI-compatible ASR
    inperson.py         # InPersonSession — diarize → per-span ASR → publish; buffers recording
    publisher.py        # RedisPublisher — XADD online-shaped payload to transcription_segments
    audio.py            # decode_to_mono (ffmpeg for non-wav)
    linker_math.py      # linker centroid math + cosine-tier classify (store/consent removed)
    embed/              # pure-numpy fbank + ONNX CAM++ embedder (linker only)
    enclave.py          # TDX attestation quote (stateless; no sealed key)
  clients/              # inperson_mic.html, live_mic.html, diart_stream_client.py (test surfaces)
  deploy/               # Dockerfile.gpu, Dockerfile.diart, GPU-SETUP.md, setup/run scripts
  tools/                # eval_diart.py, eval_diarizen.py, eval_batch.py, diart_vs_diarizen_compare.py
  scripts/              # gpu_validate_p1.sh, prefetch_*_model.py (prefetch_diarizen is STALE), setup_diart_venv.sh
  tests/                # 94 tests (contract, windowing, linker, factory, seam, service, asr, inperson)
  models/campplus.onnx  # CAM++ linker weights (gitignored; fetch/bake at build)
  pyproject.toml        # core (torch-free) deps + pytest config
```

## API surface (`service.py`)
Default port **8086**. POST auth = constant-time bearer check vs `CAPTURE_DIARIZE_TOKEN`; WS auth via
`Authorization: Bearer` header **or** `?token=` (browsers can't set WS headers). Stateless: no store,
persists nothing.

| Method | Path | Description |
|---|---|---|
| `POST` | `/v1/diarize` *(alias `/diarize`)* | `file` multipart (+ optional `workspace` form) → **heartbeat NDJSON**: blank `\n` every `CAPTURE_DIARIZE_HEARTBEAT_SEC` (8s) while the engine runs in a worker thread, then one final `{segments:[{start,end,local_speaker}], sample_rate, duration_sec, elapsed_sec}` (or `{error, detail}`). Authoritative post path + handoff target; the `remote` engine speaks exactly this shape. One reused batch diarizer behind a lock (shared buffer must not interleave). |
| `WS` | `/v1/diarize/stream?workspace=&tag=&token=` | Live incremental diarize. int16 PCM mono 16 kHz frames in; one JSON message per segment as emitted; empty binary frame (or disconnect) = meeting-end → flush tail + final `{"type":"transcript",…}`, fire post-pass, close. |
| `WS` | `/v1/inperson/stream?uid=&workspace=&token=` | In-person single-mic session — see below. |
| `GET` | `/health` | `{status, engine, version}` |
| `GET` | `/attestation?nonce=` | `{quote, engine}` — TDX quote; stub `stub_attestation_quote_not_in_tee` off-TEE |
| `GET` | `/inperson` | serves `clients/inperson_mic.html` (re-read per request) |

## In-person orchestration (P2 + P3)
`clients/inperson_mic.html` → `WS /v1/inperson/stream` → `inperson.py::InPersonSession`. One person opens
one mic and streams the room. The endpoint **accepts the socket first, then loads the diarizer model**
(building the diart pipeline is seconds-long and blocking; doing it before `accept()` times the browser
out). Mirrors the online bot (per-speaker audio → ASR → speaker-attributed segment) but the split is
**acoustic** not structural.

Per audio frame (run off the event loop in a threadpool — ASR blocks):
1. diart finalizes diarization spans;
2. each span ≥ 0.4 s → slice its single-speaker audio → **NEAR Whisper** ASR (`asr.py`,
   `POST /v1/audio/transcriptions`, `verbose_json`) → text;
3. publish `{start, end, text, speaker:<local_speaker>, completed:true}` to Redis `transcription_segments`
   (`publisher.py`) — the **same payload shape the online bot uses**, so Conclave's existing
   `connectors/capture/consumer.py` ingests it unchanged.

At meeting-end (empty frame or disconnect): upload the buffered recording to Conclave
(`CAPTURE_CONCLAVE_AUDIO_CHUNK_URL`, `file` + `metadata` + `chunk_seq=0` + `is_final=true`) → fire
Conclave's meeting-completed webhook (`CAPTURE_CONCLAVE_WEBHOOK_URL`, `platform:"inperson"`; online gets
this from the bot, in-person has no bot) → fire the authoritative DiariZen post-pass
(`CAPTURE_POSTPASS_URL`, fire-and-forget). The orchestration is transport-agnostic (diarizer/ASR/publisher
injected) so it's unit-testable with fakes. Full design + open points: `INPERSON-DESIGN.md`.

## Configuration
All `CAPTURE_*` vars live in `diarization/config.py`; the **full annotated table is in the root
`../../README.md`**. Highlights: engine = `CAPTURE_DIARIZER`; auth = `CAPTURE_DIARIZE_TOKEN`; DiariZen
knobs `CAPTURE_DIARIZEN_BATCH` (default **1 ≈ 885 MB VRAM — do not raise**), `CAPTURE_DIARIZEN_DEVICE`,
`CAPTURE_DIARIZEN_MAX_CLIP_SEC` / `CAPTURE_DIARIZE_CHUNK_SEC` / `CAPTURE_DIARIZE_AUTOCHUNK_SEC`
(windowing); remote `CAPTURE_DIARIZER_URL`; handoff `CAPTURE_POSTPASS_URL`; in-person
`CAPTURE_TRANSCRIPTION_SERVICE_*`, `CAPTURE_REDIS_URL`, `CAPTURE_SEGMENT_STREAM`,
`CAPTURE_CONCLAVE_AUDIO_CHUNK_URL`, `CAPTURE_CONCLAVE_WEBHOOK_URL`. The defaults are the **validated
production operating point** — changing one diverges from the validated engine.

## Run
```bash
# DiariZen post engine (GPU box), model pre-cached:
CAPTURE_DIARIZER=diarizen CAPTURE_DIARIZE_TOKEN=… uvicorn service:app --port 8086
# diart live engine (CPU box):
CAPTURE_DIARIZER=diart    CAPTURE_DIARIZE_TOKEN=… uvicorn service:app --port 8086
```
Build images: `deploy/Dockerfile.gpu` (DiariZen, CUDA 12.1 + torch 2.1.1 cu121, model **public**) and
`deploy/Dockerfile.diart` (diart, torch 2.2.2, gated `pyannote/segmentation-3.0` build-secret). Stand up
a fresh GPU box in ~5 commands: **`deploy/GPU-SETUP.md`** (the proven io.net Tesla T4 recipe + every
gotcha, incl. the `semver omegaconf rich tensorboardX` extras and the stale-prefetch-script trap).

## Test
**94 tests.** The torch-free suite (contract, windowing, linker math, factory, the diarize-only seam,
service, ASR, in-person) needs only `numpy` + `pytest`; real-engine tests need the matching engine venv.
```bash
# torch-free unit + contract
pytest tests/test_diarize_base.py tests/test_diarizen_engine.py tests/test_factory.py \
       tests/test_diarize_only.py tests/test_linker_math.py tests/test_inperson.py \
       tests/test_asr.py tests/test_service.py
# real diart engine (diart venv, models pre-cached offline)
.venv-diart/bin/pytest tests/test_diart_engine.py
```
On-GPU end-to-end smoke: `scripts/gpu_validate_p1.sh`. Recorded evals: `tools/eval_*.py` → `evals/` +
`EVAL-RESULTS.md`.

## Status
**Validated live end-to-end, merged to `main` 2026-06-27.** Measured (io.net Tesla T4, batch=1):
DiariZen single-pass DER **8.8%** vs diart **19.0%** (~2.1× more accurate — the reason for the two-phase
live→post architecture); ~**885 MB VRAM flat across clip length**; RTF **~0.13–0.18**; auto-chunk keeps
a 32-min clip's VRAM bounded with DER essentially unchanged (9.1% windowed vs 8.8% single-pass). The
diart port reproduces the donor's DER **exactly** (0.190 — faithful port). DiariZen weights remain
**CC-BY-NC → eval-only**; a clean commercial engine is the open follow-up. See `EVAL-RESULTS.md` for the
full tables (batch sweep, RAM/VRAM/RTF) and `INPERSON-DESIGN.md` for the post-pass-reconciliation open
point.
