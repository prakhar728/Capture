# capture — stateless meeting-capture microservice

Extracted from Recato (`recato-bot` + `runtime-api`). **Conclave's private capture engine** — it
joins meetings, captures per-speaker audio, runs structural diarization, and **streams everything
out** (segments → Redis, audio → Conclave). It persists **nothing** of its own; Conclave's TEE is
the only place content lands.

> Provenance: copied verbatim from `Recato/services/{recato-bot,runtime-api}` at extraction time
> (see `Recato/STALE.md`). The transformation to "stateless + Conclave-driven" is achieved by
> **how Conclave launches it** (config/env), not by forking the bot's internals — the bot is
> already a configurable capture service that streams to whatever URLs it's told.

## Services
| Service | Role |
|---|---|
| `services/recato-bot` | headless-browser bot: joins Meet/Zoom/Teams, captures per-speaker audio, structural diarization, publishes segments to Redis, streams audio chunks to a configurable URL |
| `services/runtime-api` | spawns/monitors bot processes (`ORCHESTRATOR_BACKEND=process` or `docker`) |
| `redis` | transient in-RAM stream buffer (`transcription_segments`) — NOT durable storage |

## How Conclave drives it (the "stateless + repoint" config)
Conclave launches a bot via `runtime-api` and supplies, per the bot's existing config knobs:
- `recordingUploadUrl` → **Conclave's `/audio-chunk` endpoint** (audio streams into Conclave's TEE, not meeting-api)
- `meetingApiCallbackUrl` → **Conclave's status-callback** (`CONCLAVE_CALLBACK_URL`)
- `TRANSCRIPTION_SERVICE_URL` → **NEAR Whisper** (ASR offloaded; no local transcription-service)
- segments → Redis `transcription_segments` (Conclave consumes as a consumer group)

## NOT included (intentionally)
- `transcription-service` (ASR → NEAR instead)
- the public `api-gateway`, `admin-api`, `dashboard`, `meeting-api` persistence (Conclave owns orchestration + persistence)

## Status
- ✅ Services extracted verbatim (byte-identical to Recato source at extraction).
- ⏳ Dead-code cleanup (drop video recording, scheduler, k8s backend) — deferred to a **verified**
  pass (don't edit working code blind; see the meta plan DELTA log).
- ⏳ Local `docker-compose` build/run + bot-joins-Meet smoke test — **user verifies** (needs a real
  Meet + warmed Google account).

## Build / run (to verify)
```
make build      # build bot + runtime-api images
docker compose up -d   # redis + runtime-api (process backend spawns the bot)
```
See `.env.example` for every config knob.
