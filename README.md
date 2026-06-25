# capture — stateless meeting-capture microservice

**Conclave's private capture engine.** It joins meetings, captures per-speaker audio, runs
structural (non-ML) diarization, transcribes via an external ASR, and **streams everything out**
(segments → Redis, audio → Conclave). It persists **nothing** of its own and runs in its **own
attested TEE** — Conclave verifies it before trusting it, then content lands only in Conclave's TEE.

> **Read this first (mental model).** Capture = `recato-bot` (the thing in the meeting) +
> `runtime-api` (the thing that spawns bots) + `redis` (a transient buffer). Conclave drives it
> over HTTP: it asks `runtime-api` to spawn a bot, the bot joins and pushes diarized + transcribed
> segments into Redis and audio to Conclave, and Conclave consumes them. Capture owns **capture +
> diarization** only — not ASR (offloaded to NEAR Whisper), not persistence, not orchestration
> (both Conclave's). This is the "Recato owns all diarization" half of the 2026-06-17 product split.

> **Provenance.** `services/{recato-bot,runtime-api}` are copied **verbatim** from
> `Recato/services/...` at extraction time (P0; see `Recato/STALE.md`). The "stateless +
> Conclave-driven" behavior is achieved by **how Conclave launches it** (config/env), *not* by
> forking the bot internals. Because the code is byte-identical to Recato, the bot still contains
> references to `meeting-api` and `transcription-service` — in the capture topology those are
> **repointed** (ASR → NEAR Whisper, callbacks/uploads → Conclave), not run locally.

## Contents
- [Services](#services)
- [End-to-end data flow](#end-to-end-data-flow)
- [runtime-api — HTTP endpoints](#runtime-api--http-endpoints)
- [recato-bot — capabilities](#recato-bot--capabilities)
- [Bot runtime control (Redis) & callbacks](#bot-runtime-control-redis--callbacks)
- [Redis streams (the wire format)](#redis-streams-the-wire-format)
- [Trust / attestation (P5)](#trust--attestation-p5)
- [Configuration](#configuration)
- [Build / run](#build--run)
- [Deploy](#deploy)
- [Things to flag (gotchas & dead code)](#things-to-flag-gotchas--dead-code)
- [Repo layout](#repo-layout)

## Services
| Service | Role |
|---|---|
| `services/recato-bot` | Headless-browser bot. Joins Meet/Teams (Playwright) or Zoom (native SDK); captures **per-speaker** audio; structural diarization; Silero VAD; confirmation-based transcription buffer; publishes segments to Redis; streams audio to a configurable URL; optional TTS/voice-agent + VNC view. |
| `services/runtime-api` | Container orchestrator — spawns/monitors bot containers via `ORCHESTRATOR_BACKEND` (`docker` \| `process` \| `kubernetes`), with idle management, lifecycle callbacks, profiles, and a TEE attestation endpoint. |
| `redis` | Transient in-RAM stream buffer (`transcription_segments`, `speaker_events_relative`) + the bot-command pub/sub bus. **NOT durable storage.** |

## End-to-end data flow
```
Conclave
  │  POST /containers  { profile, config: BOT_CONFIG{ meetingUrl, platform, redisUrl, ... } }
  ▼
runtime-api ──(docker|process|k8s backend)──► spawn recato-bot container
  ▼
recato-bot joins the meeting
  │   per-speaker audio tracks ─► Silero VAD ─► confirmation buffer (2s interval, 10s hard cap)
  │                                                   │
  │                                                   ▼  HTTP POST WAV
  │                                   TRANSCRIPTION_SERVICE_URL  ◄── NEAR Whisper (external ASR)
  │                                                   │
  ▼                                                   ▼
audio chunks ─► recordingUploadUrl (Conclave /audio-chunk)   segments ─► Redis XADD transcription_segments
                                                              │
status callbacks ─► CONCLAVE_CALLBACK_URL                     ▼
                                                       Conclave consumes (consumer group) + persists in its TEE
```
Key point: **capture streams, Conclave stores.** Redis is a buffer, not a database; the bot writes
no files it keeps; ASR happens off-box at NEAR.

## runtime-api — HTTP endpoints
Base: `http://<host>:8090` (`PORT`). Optional API-key auth (`API_KEYS`, disabled when empty).

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/containers` | Create + start a bot/container from a profile. Body merges `profile` defaults with `config` (the bot's `BOT_CONFIG`) + `metadata`. Returns `201 {name, status, ports}`. Container name = `{profile}-{meeting_id|user_id}-{hash}`. |
| `GET` | `/containers` | List containers (filter by `user_id`, `profile`). |
| `GET` | `/containers/{name}` | Inspect (status, ports, metadata; live IP enriched for K8s). |
| `DELETE` | `/containers/{name}` | Stop (SIGTERM→SIGKILL after 10s) + remove. |
| `POST` | `/containers/{name}/touch` | Heartbeat — reset the idle timer. No touch + `idle_timeout` exceeded ⇒ container dies. |
| `POST` | `/containers/{name}/exec` | Execute a command inside the container. **Privileged, unrestricted.** |
| `GET` | `/containers/{name}/wait` | Long-poll until a target state is reached. |
| `GET` | `/profiles` | List available container profiles (from `PROFILES_PATH` YAML, SIGHUP hot-reload). |
| `GET` | `/health` | Health + container counts. (O(N) Redis scan — see gotchas.) |
| `GET` | `/attestation?nonce=` | TDX attestation quote — see [Trust / attestation](#trust--attestation-p5). |

**Backends** (`ORCHESTRATOR_BACKEND`): `docker` (unix socket; memory+shm limits, CPU ignored),
`process` (subprocess; minimal limits; for local/Lite), `kubernetes` (full limits/GPU; **untested**).
**Lifecycle callbacks** fire on `stopped`/`failed` with retry backoff (`1,5,30`s); `callback_url`
has SSRF protection (private IPs/loopback/metadata blocked unless `ALLOW_PRIVATE_CALLBACKS`).
**State** lives only in Redis; `reconcile_state()` on startup recovers orphans after a crash.

## recato-bot — capabilities
- **Platforms:** Google Meet & Teams via Playwright (Chrome/Edge); Zoom via native SDK (binaries not bundled).
  | Platform | Audio capture | Speaker identity |
  |---|---|---|
  | Google Meet | N per-participant `<audio>`/`<video>` streams | DOM speaking-indicator voting/locking (3 votes @ 70% ⇒ permanent lock) |
  | MS Teams | 1 mixed stream, routed by live-caption boundaries | caption author `[data-tid="author"]` (no voting) |
  | Zoom | SDK raw-audio callback / PulseAudio fallback | SDK participant metadata |
- **Structural diarization** (no acoustic ML): per-speaker stream discovery (`audio.ts`) + DOM/caption
  name resolution (`speaker-identity.ts`). Screen-share tracks labeled "Presentation".
- **VAD:** Silero filters silence before ASR to save compute (`vad.ts`).
- **Confirmation buffer** (`speaker-streams.ts`): resubmits full buffer every 2s; emits drafts
  (`completed:false`, ~2s latency); confirms (`completed:true`) after 2 matching results; 10s wall-clock flush.
- **Per-speaker language**: auto-detect on first chunk, then lock to skip re-detection.
- **Hallucination filter**: junk-phrase + repetition lists (`services/hallucinations/`).
- **Recording** (`recording.ts`): audio-file capture + upload to a configurable URL (Conclave's
  `/audio-chunk` in this topology; S3/MinIO knobs also present).
- **Capability flags** (in `BOT_CONFIG`): `transcribeEnabled` (default on), `voiceAgentEnabled`
  (TTS/speak, off), `cameraEnabled` (avatar, off), `videoReceiveEnabled` (off ⇒ ~87% CPU saved).
  Default config = "recorder bot" (transcribe only).
- **Authenticated join:** `authenticated:true` + S3 creds ⇒ bot loads a warmed Google profile
  (persistent Chromium context), joins as the signed-in user, skips lobby; profile synced to/from
  S3/MinIO on exit. **Google Meet validated; Teams blocked on consumer accounts.**
- **VNC view:** every bot runs Xvfb + fluxbox + x11vnc + websockify (noVNC on 6080) so the browser
  is viewable live.
- **Browser-session mode** (`mode:"browser_session"`): persistent Chromium with CDP (9222/9223) +
  SSH instead of joining a meeting.

## Bot runtime control (Redis) & callbacks
The bot subscribes to `bot_commands:meeting:<meeting_id>`:
```bash
redis-cli PUBLISH bot_commands:meeting:123 '{"action":"leave"}'
redis-cli PUBLISH bot_commands:meeting:123 '{"action":"reconfigure","language":"es"}'
redis-cli PUBLISH bot_commands:meeting:123 '{"action":"speak","text":"Hi","provider":"piper","voice":"auto"}'
redis-cli PUBLISH bot_commands:meeting:123 '{"action":"speak_audio","audio_base64":"...","format":"wav"}'
```
**Status callbacks** (HTTP POST to `CONCLAVE_CALLBACK_URL`): `joining`, `awaiting_admission`,
`active`, `completed`, `failed`. **Bot-enforced auto-leave** via `automaticLeave` in `BOT_CONFIG`:
`waitingRoomTimeout`, `everyoneLeftTimeout`, `noOneJoinedTimeout` (absolute `max_bot_time` is *not*
bot-enforced — that's the server/scheduler's job, which is not wired here; see gotchas).

## Redis streams (the wire format)
```
XADD transcription_segments * payload '{"type":"transcription","token":"<JWT>","uid":"<session>",
  "segments":[{"start":19.0,"end":34.0,"text":"...","speaker":"Alice","completed":false,
  "absolute_start_time":"...","absolute_end_time":"..."}]}'
```
- `completed:false` = draft (immediate); `completed:true` = confirmed (replaces draft).
- `absolute_*` = UTC stamped by the bot; `start/end` = relative seconds (back-compat key).
- Speaker lifecycle on `speaker_events_relative` (`SPEAKER_START`/`STOP`, participant name).

## Trust / attestation (P5)
`runtime-api` exposes **`GET /attestation?nonce=<n>`** → `{"quote":"<hex TDX quote>"}`
(`runtime_api/api.py`, backed by `runtime_api/enclave.py`). A client (Conclave) fetches the quote
and verifies this capture CVM is the real, unmodified enclave **before routing meetings to it**.
Capture is stateless, so it needs **no sealed key** — only the quote. Outside a TEE
(`IN_TEE != "true"`) it returns a tagged stub (`stub_attestation_quote_not_in_tee`) so local dev and
tests stay up. `DSTACK_AGENT_URL` optionally overrides the dstack agent socket.

## Configuration
**runtime-api** (`services/runtime-api`, full table in its README):

| Var | Default | Description |
|---|---|---|
| `ORCHESTRATOR_BACKEND` | `docker` | `docker` \| `process` \| `kubernetes` |
| `REDIS_URL` | `redis://localhost:6379/0` | State store + stream buffer |
| `PROFILES_PATH` | `profiles.yaml` | Container/bot profile templates |
| `HOST` / `PORT` | `0.0.0.0` / `8090` | Bind address |
| `API_KEYS` | _(empty)_ | Comma-sep keys; **empty ⇒ no auth** |
| `CALLBACK_RETRIES` / `CALLBACK_BACKOFF` | `3` / `1,5,30` | Lifecycle callback retry |
| `ALLOW_PRIVATE_CALLBACKS` | `false` | Permit RFC1918/loopback callback URLs (local only) |
| `IDLE_CHECK_INTERVAL` | `30` | Idle-sweep cadence |
| `DOCKER_HOST` / `DOCKER_NETWORK` | socket / `bridge` | Docker backend |
| `K8S_*` | — | Kubernetes backend (namespace, SA, pull policy/secret) |

**capture-level / repointing** (`.env.example`):

| Var | Description |
|---|---|
| `TRANSCRIPTION_SERVICE_URL` | **NEAR Whisper** ASR endpoint (no local transcription-service) |
| `TRANSCRIPTION_SERVICE_TOKEN` / `TRANSCRIPTION_MODEL` | ASR auth + model |
| `CONCLAVE_CALLBACK_URL` | Where bot status callbacks go |
| `MINIO_ENDPOINT` / `S3_ENDPOINT` | Object store for warmed-profile + recording upload |

**bot** (`BOT_CONFIG` JSON env, set per-launch by Conclave via `runtime-api`): `platform`,
`meetingUrl`, `botName`, `meeting_id`, `redisUrl`, `automaticLeave{...}`, capability flags,
`authenticated` + `userdataS3Path`/`s3*` creds, `mode`.

## Build / run
```bash
make build          # build bot + runtime-api images (build-bot, build-runtime)
make up             # docker compose up -d  (redis + runtime-api; process backend spawns the bot)
make down           # tear down
make logs           # follow logs
```
See `.env.example` for every config knob. (`VERSION` = `0.1.0-p0`.)

## Deploy
- **`deploy/dstack/`** — TEE deployment on dstack (Phala TDX): bot + runtime-api + redis only
  (stateless; no postgres/gateway/dashboard), sha256-pinned images, `IN_TEE=true`, dstack socket,
  and a **sealed `browser-data` volume** for the warmed Google profile. See `deploy/dstack/README.md`.
- **`deploy/compose/`** — local compose; points to the top-level `docker-compose.yml`.

## Things to flag (gotchas & dead code)
- **ASR is offloaded to NEAR Whisper** — there is no local `transcription-service` here; the bot's
  internal references to it are repointed via `TRANSCRIPTION_SERVICE_URL`.
- **Not included by design:** `transcription-service`, public `api-gateway`, `admin-api`,
  `dashboard`, and `meeting-api` persistence (Conclave owns orchestration + persistence).
- **Deferred dead-code cleanup (don't trust blindly):** `scheduler.py` + `scheduler_api.py` are
  fully implemented but **never wired into `main.py`** (so `max_bot_time` is not enforced here); the
  Kubernetes backend is **untested**; video-recording paths still exist. Cleanup deferred to a
  *verified* pass — don't edit working code blind.
- **Security defaults:** `runtime-api` auth is **off** when `API_KEYS` is empty; CORS defaults to
  `*`; `/exec` runs **arbitrary commands, unrestricted**. Lock these down before any exposed deploy.
- **Joining Google Meet needs a warmed, authenticated Google profile** (sealed in the dstack
  `browser-data` volume). The entrypoint clears a stale Chromium `SingletonLock` on start.
- **Attestation is a stub outside a TEE** — `/attestation` only returns a real quote when
  `IN_TEE=true` and the dstack agent is reachable.
- **Platform reliability:** Google Meet ~7.8% join-stage failures; Teams works in prod but has open
  regressions and consumer-account auth is blocked; Zoom is self-hosted-only and needs your own
  Marketplace app + SDK binaries.
- **Verification status:** local `docker compose` build/run + bot-joins-Meet smoke test is **user-verified**
  (needs a real Meet + warmed account); not yet confirmed since extraction.

## Repo layout
```
capture/
  docker-compose.yml      redis + runtime-api (local)
  Makefile                build / up / down / logs
  .env.example            every config knob
  VERSION                 0.1.0-p0
  deploy/
    dstack/               TEE (Phala TDX) deploy — sealed warmed-profile volume
    compose/              local compose pointer
  services/
    runtime-api/          orchestrator (FastAPI): /containers, /profiles, /health, /attestation
      runtime_api/{api,main,config,profiles,state,lifecycle,enclave}.py
      runtime_api/backends/{docker,process,kubernetes}.py
      runtime_api/{scheduler,scheduler_api}.py   # implemented, NOT wired
    recato-bot/           the in-meeting bot
      core/src/index.ts                          # runBot() orchestrator
      core/src/platforms/{googlemeet,msteams,zoom,shared}/
      core/src/services/{audio,speaker-identity,speaker-streams,
                         transcription-client,segment-publisher,vad,
                         recording,unified-callback}.ts
```
Per-service detail lives in `services/recato-bot/README.md` and `services/runtime-api/README.md`.
