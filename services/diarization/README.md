# capture/services/diarization — acoustic diarization (identity-free)

capture's **acoustic** diarizer: one mixed audio stream → `{start, end, local_speaker}` segments. It
answers *"who (locally) spoke when"* and **nothing else** — no transcription (capture offloads ASR to
NEAR Whisper), no identity (VFTE matches `local_speaker` → a known person downstream).

> **Why this exists.** Today `recato-bot` does only *structural* diarization — the meeting platform
> pre-separates speakers into per-participant streams, so the bot just labels them. That breaks for a
> single mixed mic (an in-person room), where the speakers are acoustically tangled in one channel.
> This service is the **acoustic ML** path for that case, ported from the validated diart+DiariZen
> engines in `FPM-diarizen-prod @ feat/diarization-buildout`.

## The boundary (load-bearing — do not blur)
| Owns | Layer |
|---|---|
| **transcription + diarization** (incl. the DiariZen cross-window CAM++ **linker**) | **capture** (here) |
| **identity**: CAM++ embed → **match/search** the voiceprint store → **tag** speakers; consent | **VFTE / FPM** |
| orchestration, persistence, ASR∥diarization **merge** (`[speaker] text`), KB | **Conclave** |

This service emits the **left half** of the old fused segment — `{start, end, local_speaker}` only.
`voiceprint_id / name / decision / confidence` are VFTE's and are added downstream (migration P4). The
seam that drops identity is `diarization/diarize_only.py` (it replaces the donor's identity-fused
`postpass.py`). `tests/test_diarize_only.py` locks this: any leak of an identity field or any import of
a store/consent/identity layer fails the suite.

### Two CAM++ roles travel separately (R4)
The DiariZen windowed path uses a CAM++ embedder as an **ephemeral cross-window linker** — it stitches a
long meeting's per-window speaker labels into stable `g0, g1, …` ids, **in memory, no store**
(`diarization/diarizen_engine.py::_EphemeralSpeakerLinker`, math in `diarization/linker_math.py`). That
is *not* identity: it never reads or writes any voiceprint store. Identity-matching the persistent store
is VFTE's job, with the *same* CAM++ model — same model, two jobs, two services.

## Engines (one codebase, two incompatible venvs)
`CAPTURE_DIARIZER` selects the engine (`diarization/factory.py`):

| `CAPTURE_DIARIZER` | Engine | Role | torch | venv |
|---|---|---|---|---|
| `diart` (default) | diart streaming | **live**, incremental, CPU | 2.2.2 | `requirements-diart.txt` |
| `diarizen` | DiariZen WavLM+VBx (batch) | **post**, authoritative, GPU | 2.1.1 | `requirements-diarizen.txt` |
| `remote` | forwards audio to a standalone `diarizen` box | post, torch-free caller | — | core only |

diart (2.2.2) and DiariZen (2.1.1) pin **incompatible** torch — never one process. Each engine's import
is lazy, so the core stays torch-free; install only the venv for the engine you run. The live→post
**handoff** (meeting-end → POST the recording to the authoritative box) is `CAPTURE_POSTPASS_URL`.

## Layout
```
services/diarization/
  diarization/            # the package (torch-free to import)
    base.py               # StreamingDiarizer + Segment{start,end,local_speaker}   [verbatim donor]
    diart_engine.py       # diart live adapter                                     [verbatim donor]
    diarizen_engine.py    # DiariZen batch + windowing + ephemeral linker          [verbatim donor]
    remote_engine.py      # forwards to a standalone diarizen box                  [verbatim donor]
    mock.py               # deterministic test diarizer                            [verbatim donor]
    linker_math.py        # linker centroid math + classify (store/consent removed)
    embed/                # pure-numpy fbank + ONNX CAM++ embedder (linker only)   [verbatim donor]
    diarize_only.py       # THE SEAM: drive diarizer → {start,end,local_speaker}, no identity
    factory.py            # CAPTURE_DIARIZER → engine
    config.py             # diarization knobs only (CAPTURE_* env); no identity/store
    enclave.py            # TDX attestation quote (stateless; no sealed key)
  models/campplus.onnx    # linker embedder weights (gitignored; fetch at build)
  tools/diart_vs_diarizen_compare.py   # accuracy/DER parity harness
  tests/                  # ported diarize-only suite + the wire-shape/store-free contract
```

## Test
The torch-free suite (contract, windowing, linker, factory, seam) needs only `numpy` + `pytest`; the
real-engine tests need the matching engine venv.
```bash
# torch-free unit + contract tests
pytest tests/test_diarize_base.py tests/test_diarizen_engine.py tests/test_factory.py tests/test_diarize_only.py
# real diart engine (in the diart venv, models pre-cached offline)
.venv-diart/bin/pytest tests/test_diart_engine.py
```

## Status
**P1 of the diarization migration** (`../../DIARIZATION-MIGRATION.md`). The engine + seam + tests are in;
the FastAPI surface (`/v1/diarize` POST, `/v1/diarize/stream` WS, meeting-end handoff) lands next. The
in-person **ingress** that feeds this service (browser room-mic → capture) is **P2** — open design
questions are tracked in the migration doc.
