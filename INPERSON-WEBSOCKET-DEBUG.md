# In-Person WebSocket — Debugging Snapshot & Resume Guide

**Branch:** `debug/inperson-websocket` · **Snapshot:** capture `b137e10` · **Frozen:** 2026-07-06

This worktree preserves the **full WebSocket implementation** of the in-person recording path at the end of a
long debugging effort, so it can be picked up later. `main` will move on to a **chunked-HTTP transport**
(see `../CHUNKED-TRANSPORT-PLAN.md`) which retires this WS. Everything here is the WS as it stood — decoupled,
keepalive-disabled, finalize-on-drop — plus the diagnostic tools and the root-cause finding.

> **TL;DR of why we stopped debugging the WS:** the code is *fine*. The **Phala dstack gateway abruptly kills
> long-lived WebSocket connections** (`1006`, zero backpressure, variable ~2–4 min). Proven — not our code.
> Reviving the WS means beating the gateway (reconnect+resume, or a gateway timeout knob), not fixing our app.

---

## 1. What this path does

One person opens one mic → the browser streams 16 kHz mono int16 PCM over a WebSocket to the diart service →
diart diarizes + ASRs each span live and streams `{start,end,text,speaker}` back → on stop, the full recording
is uploaded to Conclave and the authoritative **DiariZen** GPU post-pass produces the final transcript.

**Server (this repo):** `services/diarization/service.py` → `inperson_stream` WS handler + `InPersonSession`
(`services/diarization/diarization/inperson.py`).
**Client:** `conclave-shape-rotator/external/shape-rotator-os/apps/os/src/renderer/inperson-record.js` (creates
the `WebSocket`, sends worklet frames, renders returned segments). Config in `.../apps/os/inperson-node.js`.
**Receiver:** Conclave `/api/webhooks/capture/meeting-completed` + `/api/capture/audio-chunk` + DiariZen worker.

## 2. Current state of the code (what's already fixed on this branch)

The WS went through a fix ladder — each pushed the drop **later** but none cured it:

| Fix | Commit | Effect |
|---|---|---|
| Survive transient ASR errors (retry 3×, skip span) | `8ddec1f` | one flaky ASR call can't tear down the session |
| Skip finalize on client cancel (WS 4001) | `4d227c1` | a canceled recording never enters the pipeline |
| Pin `torchvision==0.17.2` +cpu | `331b99b` | diarizer stops crashing on load (`torchvision::nms`) |
| **Finalize-on-drop** | `559fbcc` | salvage the recording + fire DiariZen even if the WS drops |
| **Producer/consumer decouple** | `b137e10` | reader only buffers+diarizes+queues; ASR runs on a separate task so a slow ASR can't stall the socket. **Drop went 73s → 174s.** |

Also live but **not** committed here (they're deploy/runtime config, documented in `../DEPLOYMENT-GUIDE.md`):
- **WS keepalive disabled** in the compose command: `--ws-ping-interval 864000 --ws-ping-timeout 864000`
  (G5 — the gateway doesn't relay uvicorn's PING → `1011` at ~60s without this).

## 3. The root cause (proven, definitive)

After the decoupling still dropped, we attached to the Electron app over the **Chrome DevTools Protocol**
(`--remote-debugging-port=9222`) and polled the live socket's `bufferedAmount`:

```
recording held 174s → readyState=3, close code=1006, clean=false, bufferedAmount=0 THE ENTIRE TIME
```

- `bufferedAmount = 0` throughout → **zero backpressure**: the app was sending fine AND the server was
  draining fine. Not the app, not diarize, not ASR.
- `1006`, `clean=false` → **abnormal transport close, no WebSocket handshake** → the **TCP was killed by the
  gateway** (the mandatory dstack ingress; you can't tune or observe it).
- A bare **silence probe held 240s** (see `debug-tools/ws-hold-probe.py`) while real recordings die at
  70–174s → it's **flaky, not a fixed limit**. Long-lived WS through this gateway is just unreliable.

See `../DEPLOYMENT-GUIDE.md` **G17**, `../discoveries/PHALA-TEE-DEPLOY-DIFFICULTIES.md`, and memory
`inperson-ws-drop-rootcause`.

## 4. If you want to REVIVE the WS (what's left to try)

The app is well-behaved; the fight is with the gateway. Options, roughly in order of promise:

1. **Client reconnect + server session-resume.** Treat `1006` as "reconnect, don't end." The client opens a
   fresh WS with the same `uid` and keeps streaming; the server keys `InPersonSession` by `uid` and resumes
   the diarizer instead of finalizing. Needs: server session registry keyed by uid; don't finalize on a
   non-4001 drop (wait for an explicit end); stitch diarizer state across sockets (or accept a seam — DiariZen
   fixes it authoritatively anyway). This is the most likely path to a working WS.
2. **Ask Phala about a gateway WS idle/max-lifetime knob.** Draft help message is in the chat history / the
   `1006` help post. If the gateway exposes a timeout config, this could be a one-line fix.
3. **A dedicated WS-aware ingress** (if dstack ever offers one). Not available as of 2026-07.
4. **Shorten the connection lifetime deliberately** — reconnect every ~90s proactively (before the gateway
   kills it). Basically option 1 with a timer instead of reacting to `1006`.

If none of these land, the answer is the **chunked-HTTP transport** on `main` (`../CHUNKED-TRANSPORT-PLAN.md`)
— short request/response is what the gateway is built for.

## 5. Key files

- `services/diarization/service.py` — `inperson_stream` (the WS handler, ~line 329) + `_upload_recording`,
  `_notify_meeting_completed`, the producer/consumer split (`_asr_consumer`, `span_q`, `_FINALIZE_DRAIN_SEC`).
- `services/diarization/diarization/inperson.py` — `InPersonSession`: `feed_audio` (reader, ASR-free) /
  `transcribe_and_publish` (consumer) / `finish_diarize`. Coupled `feed()`/`finish()` kept for tests.
- `services/diarization/tests/test_inperson.py` + `test_service.py` — 28 green (unit + WS handler).
- Client: `…/apps/os/src/renderer/inperson-record.js` (`begin()` ~line 104: getUserMedia → AudioWorklet →
  `new WebSocket` → `sock.send`), `inperson-pcm-worklet.js`, `inperson-node.js` (`cfg()`).

## 6. Diagnostic tools (in `debug-tools/`)

- **`ws-hold-probe.py`** — bare client that streams silence for N seconds and reports how long the socket
  holds. Proves whether the gateway kills a *clean* WS (it held 240s). Run:
  `python3 ws-hold-probe.py <conclave-app-id> <capture-token> [seconds]` (needs `pip install websockets`).
- **`cdp-ws-monitor.py`** — attaches to the running Electron app over CDP and polls the recording socket's
  `readyState` + `bufferedAmount` + close code. This is what proved the `1006`/zero-backpressure finding.
  Launch the app with the debug port first:
  ```
  cd .../apps/os
  CONCLAVE_API_BASE=https://<app>-8000.dstack-pha-prod5.phala.network \
  CONCLAVE_CAPTURE_WS_BASE=wss://<app>-8087.dstack-pha-prod5.phala.network \
  CONCLAVE_CAPTURE_TOKEN=<token> SRWK_DEVTOOLS=1 \
    ../../node_modules/.bin/electron . --remote-debugging-port=9222
  ```
  then `python3 cdp-ws-monitor.py` and record. (Note: `npm run os:dev -- --flag` does NOT forward the flag —
  the double-npm swallows it; launch electron directly.)

## 7. Prod coordinates (as of freeze)
- Conclave CVM app-id `6393f9ef6c41aefc174a032e710f2bc8a6605e89`, cvm-id `5b6621bb-7c1d-4187-9c16-14ee81b96cb8`.
- diart WS: `wss://<app-id>-8087.dstack-pha-prod5.phala.network/v1/inperson/stream?uid=&workspace=&token=&store_audio=`.
- capture token (`CAPTURE_DIARIZE_TOKEN`): in `../environments/deploy-tonight.env`.
- Read diart logs: `phala cvms logs <app-id> -c dstack-capture-diart-1 -t -n 60`.
- Full ops runbook: `../DEPLOYMENT-GUIDE.md`.

## 8. How to run the WS locally (to reproduce/iterate)
Locally the WS **works** (localhost tolerates long-lived sockets — no gateway), so the bug only reproduces
through the Phala gateway. To iterate on the handler logic: run the diart service natively (see memory
`native-diart-local-ws-drop` — Docker Desktop's Mac VM also drops long WS, so run native), point the app at it
(`CONCLAVE_CAPTURE_WS_BASE=ws://localhost:8086`), and use `test_inperson.py` / `test_service.py` for unit-level
work. To reproduce the *prod* drop you must go through the gateway (record against the CVM + `cdp-ws-monitor.py`).
