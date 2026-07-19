"""capture acoustic-diarization service — FastAPI surface over the diart/DiariZen engines.

Two surfaces, both routed through the identity-free seam (`diarization/diarize_only.py`), so neither
ever computes or returns identity — only `{start, end, local_speaker}`:

  POST /v1/diarize  (alias /diarize)   one mixed recording → diarized segments, as a heartbeat NDJSON
                                       stream (a blank line every few seconds while the engine runs,
                                       then one final {segments:[…]} line). This is the AUTHORITATIVE
                                       post path (DiariZen) and the target of the meeting-end handoff;
                                       the ported `remote_engine` speaks exactly this shape.

  WS   /v1/diarize/stream              live, incremental diarization. int16 PCM mono 16 kHz frames in;
                                       each segment is one JSON message as the engine emits it; an empty
                                       binary frame (or disconnect) = meeting-end → flush tail + final
                                       transcript, fire the post-pass handoff, close. This is the LIVE
                                       path (diart). Browsers can't set WS headers, so the bearer token
                                       may be passed as ?token=.

Engine is chosen by CAPTURE_DIARIZER (diart live | diarizen post | remote). A deployment normally plays
ONE role — a CPU diart box serving the WS, or a GPU diarizen box serving POST — but both surfaces work
with whatever engine is configured. Stateless: holds no store, persists nothing; `/attestation` lets a
client verify the enclave before routing audio here.

Run (live/diart box):   CAPTURE_DIARIZER=diart    CAPTURE_DIARIZE_TOKEN=… uvicorn service:app --port 8086
Run (post/diarizen box): CAPTURE_DIARIZER=diarizen CAPTURE_DIARIZE_TOKEN=… uvicorn service:app --port 8086
"""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field

import numpy as np
from fastapi import Depends, FastAPI, Form, Header, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from diarization import config
from diarization import metrics
from diarization.asr import NearWhisperTranscriber, build_transcriber
from diarization.audio import AudioDecodeError, decode_to_mono
from diarization.diarize_only import segment_dict
from diarization.enclave import get_attestation_quote
from diarization.factory import DiarizerUnavailable, build_diarizer
from diarization.inperson import InPersonSession
from diarization.publisher import RedisPublisher

log = logging.getLogger("capture-diarization")
logging.basicConfig(level=logging.INFO)

app = FastAPI(title="capture acoustic diarization (diart | diarizen)", version=config.SERVICE_VERSION)

_TOKEN = os.environ.get("CAPTURE_DIARIZE_TOKEN", "")
# Heartbeat cadence while a batch engine runs — keeps a TEE gateway from dropping the (minutes-long)
# diarize as idle. Must be < the gateway idle timeout; 8s is comfortably under typical proxy defaults.
_HEARTBEAT_SEC = float(os.environ.get("CAPTURE_DIARIZE_HEARTBEAT_SEC", "8"))
# Deliberate-abort close code from the browser (application range 3000-4999). A stream
# that closes with this code is a user CANCEL → skip finalize entirely so a canceled
# recording never enters the pipeline. A genuine drop (1006/1001) still finalizes.
CANCEL_CLOSE_CODE = 4001


def _check_token(presented: str) -> bool:
    if not _TOKEN:
        return False
    return hmac.compare_digest(presented, _TOKEN)


def require_token(authorization: str = Header(default="")) -> None:
    """Constant-time bearer-token check against $CAPTURE_DIARIZE_TOKEN (POST path)."""
    if not _TOKEN:
        raise HTTPException(503, "service token not configured (CAPTURE_DIARIZE_TOKEN unset)")
    prefix = "Bearer "
    presented = authorization[len(prefix):] if authorization.startswith(prefix) else ""
    if not _check_token(presented):
        raise HTTPException(401, "invalid or missing bearer token")


# ── POST path: one reused batch diarizer, serialized (shared buffer must not interleave) ──

_post_diarizer = None
_post_lock = threading.Lock()


def _get_post_diarizer():
    """Lazy single batch diarizer for the POST path; the torch model loads on first finish()."""
    global _post_diarizer
    if _post_diarizer is None:
        _post_diarizer = build_diarizer(mode="batch")
    return _post_diarizer


def _run_diarize(audio, sr: int, workspace: str):
    """Blocking diarize, serialized. Runs in a thread off the event loop.

    Collects BOTH feed() and finish() output so the POST path is engine-agnostic: a batch engine
    (DiariZen) emits everything at finish() with empty feeds, while an incremental engine (diart)
    emits during feed() — either way the full segment set is returned, sorted.
    """
    d = _get_post_diarizer()
    with _post_lock:
        d.start(workspace or "post")
        segs = list(d.feed(audio, sr))
        segs.extend(d.finish())
        segs.sort(key=lambda s: (s.start, s.local_speaker))
        return segs


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "engine": config.DIARIZATION_ENGINE, "version": config.SERVICE_VERSION}


@app.get("/inperson")
def inperson_page():
    """Serve the in-person mic client (human-testing surface). Re-read per request for live edits."""
    from pathlib import Path

    from fastapi.responses import HTMLResponse
    html = Path(__file__).parent / "clients" / "inperson_mic.html"
    return HTMLResponse(html.read_text())


@app.get("/attestation")
def attestation(nonce: str = "") -> dict:
    """TDX attestation quote (stateless box — quote only). Stub outside a TEE."""
    return {"quote": get_attestation_quote(nonce), "engine": config.DIARIZATION_ENGINE}


@app.post("/v1/diarize", dependencies=[Depends(require_token)])
@app.post("/diarize", dependencies=[Depends(require_token)])
async def diarize(file: UploadFile, workspace: str = Form("")):
    """Diarize one mixed recording → `{start,end,local_speaker}` segments, heartbeat NDJSON.

    A `\\n` heartbeat every few seconds while the engine runs in a worker thread (keeps a TEE gateway
    connection alive), then a single final JSON line:
        {segments:[{start,end,local_speaker}], sample_rate, duration_sec, elapsed_sec}
    or {error, detail} on failure. The client ignores blank lines and parses the last non-blank line.
    """
    try:
        audio = decode_to_mono(await file.read())
    except AudioDecodeError as exc:
        raise HTTPException(400, f"audio decode failed: {exc}")
    except DiarizerUnavailable as exc:
        raise HTTPException(503, str(exc))
    sr = config.TARGET_SAMPLE_RATE
    dur = len(audio) / sr if sr else 0.0

    async def stream():
        t0 = time.monotonic()
        fut = asyncio.get_running_loop().run_in_executor(None, _run_diarize, audio, sr, workspace)
        while not fut.done():
            yield b"\n"  # heartbeat — blank line, keeps the connection non-idle
            await asyncio.sleep(_HEARTBEAT_SEC)
        try:
            segs = fut.result()
        except DiarizerUnavailable as exc:
            yield (json.dumps({"error": "engine_unavailable", "detail": str(exc)}) + "\n").encode()
            return
        except Exception as exc:  # noqa: BLE001 — surface as a JSON error line, not a dropped stream
            log.exception("diarize failed")
            yield (json.dumps({"error": "diarize_failed", "detail": str(exc)[:300]}) + "\n").encode()
            return
        elapsed = time.monotonic() - t0
        log.info("diarized ws=%s dur=%.1fs -> %d segs in %.1fs (rtf=%.2f)",
                 workspace or "-", dur, len(segs), elapsed, elapsed / dur if dur else 0.0)
        yield (json.dumps({
            "segments": [segment_dict(s) for s in segs],
            "sample_rate": sr,
            "duration_sec": round(dur, 3),
            "elapsed_sec": round(elapsed, 3),
        }) + "\n").encode()

    return StreamingResponse(stream(), media_type="application/x-ndjson")


# ── meeting-end handoff: live box → authoritative post box ──

def _wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    import io
    import wave
    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm16.tobytes())
    return buf.getvalue()


async def _post_recording(url: str, audio: np.ndarray, sample_rate: int, workspace: str) -> None:
    """Fire the authoritative post-pass: POST the recording to {url}/v1/diarize."""
    import httpx
    headers = {"Authorization": f"Bearer {config.POSTPASS_TOKEN}"} if config.POSTPASS_TOKEN else {}
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(600.0)) as client:
            resp = await client.post(
                f"{url.rstrip('/')}/v1/diarize", headers=headers,
                files={"file": ("meeting.wav", _wav_bytes(audio, sample_rate), "audio/wav")},
                data={"workspace": workspace})
        log.info("post-pass handoff → %s [%s]", url, resp.status_code)
    except Exception as exc:  # noqa: BLE001
        log.warning("post-pass handoff to %s failed: %s", url, exc)


def trigger_postpass(audio: np.ndarray, workspace: str, sample_rate: int) -> None:
    """Meeting-end → fire-and-forget the authoritative post-pass (no-op if CAPTURE_POSTPASS_URL unset).

    Schedules the slow POST as a background task so the socket can close immediately (the post-pass is
    minutes long and lives on the GPU box). The handoff target is this same service's POST contract.
    """
    url = config.POSTPASS_URL
    if not url or audio.size == 0:
        return
    asyncio.create_task(_post_recording(url, audio, sample_rate, workspace))


# ── WS path: live incremental diarization (diart), identity-free ──

@app.websocket("/v1/diarize/stream")
async def diarize_stream(ws: WebSocket, workspace: str = "default", tag: str = "live", token: str | None = None):
    """Live real-time diarize over a WebSocket — emits `{start,end,local_speaker}` only.

    Connect = meeting-start; an empty binary frame (or disconnect) = meeting-end → post-pass handoff.
    Frames are int16 PCM mono 16 kHz; each segment is one JSON message as the engine emits it; on a
    graceful end the tail + a final `{"type":"transcript",...}` are sent, the recording is handed to
    the authoritative post-pass, then the socket closes. Auth via `Authorization` header OR ?token=.
    """
    presented = token or ""
    hdr = ws.headers.get("authorization", "")
    if hdr.startswith("Bearer "):
        presented = hdr[len("Bearer "):]
    if not _check_token(presented):
        await ws.close(code=1008)  # policy violation (auth)
        return
    try:
        diarizer = build_diarizer()
    except DiarizerUnavailable:
        await ws.close(code=1011)  # engine venv not installed
        return

    await ws.accept()
    sr = config.TARGET_SAMPLE_RATE
    diarizer.start(workspace)
    recording: list[np.ndarray] = []
    collected = []
    try:
        while True:
            frame = await ws.receive_bytes()
            if not frame:                          # empty frame = meeting-end sentinel
                break
            chunk = np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768.0
            recording.append(chunk)
            for seg in await run_in_threadpool(diarizer.feed, chunk, sr):
                collected.append(seg)
                await ws.send_json(segment_dict(seg))
        for seg in await run_in_threadpool(diarizer.finish):
            collected.append(seg)
            await ws.send_json(segment_dict(seg))
        collected.sort(key=lambda s: (s.start, s.local_speaker))
        await ws.send_json({"type": "transcript", "segments": [segment_dict(s) for s in collected]})
        trigger_postpass(np.concatenate(recording) if recording else np.zeros(0, np.float32),
                         workspace, sr)
        await ws.close()
    except WebSocketDisconnect:
        await run_in_threadpool(diarizer.finish)   # abrupt disconnect: finalize internally
        trigger_postpass(np.concatenate(recording) if recording else np.zeros(0, np.float32),
                         workspace, sr)


# ── in-person path (P2 + P3): browser room-mic → diarize + ASR + publish ──

# Producer/consumer knobs for the live WS (see inperson_stream). The reader never blocks on ASR; it
# hands finalized diarization spans to a bounded queue that a separate ASR task drains. Overflow drops the
# OLDEST un-transcribed span so the live preview stays current — lossless audio + DiariZen make it safe.
_SPAN_QUEUE_MAX = 64          # max un-transcribed spans buffered before we start dropping the oldest
_FINALIZE_DRAIN_SEC = 8.0     # at Stop, best-effort drain the live queue this long, then fire the authoritative path

async def _upload_recording(audio: np.ndarray, sample_rate: int, uid: str) -> None:
    """Upload the buffered in-person recording to Conclave (Conclave owns the audio + the identify embed).

    Matches Conclave's POST /api/capture/audio-chunk contract: a `file` plus a `metadata` JSON (with
    meeting_id + format), `chunk_seq`, and `is_final`. We send the whole recording as one final chunk.
    """
    url = config.CONCLAVE_AUDIO_CHUNK_URL
    if not url or audio.size == 0:
        return
    import httpx
    headers = {"Authorization": f"Bearer {config.CONCLAVE_AUDIO_CHUNK_TOKEN}"} if config.CONCLAVE_AUDIO_CHUNK_TOKEN else {}
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(120.0)) as client:
            resp = await client.post(
                f"{url.rstrip('/')}", headers=headers,
                files={"file": (f"{uid}.wav", _wav_bytes(audio, sample_rate), "audio/wav")},
                data={"metadata": json.dumps({"meeting_id": uid, "format": "wav"}),
                      "chunk_seq": "0", "is_final": "true"})
        log.info("in-person recording uploaded → Conclave [uid=%s, %.1fs, %s]",
                 uid, audio.size / sample_rate, resp.status_code)
    except Exception as exc:  # noqa: BLE001
        log.warning("recording upload for uid=%s failed: %s", uid, exc)


async def _notify_meeting_completed(uid: str, workspace: str, store_audio: bool = True) -> None:
    """Tell Conclave the in-person meeting ended → it finalizes (materialize → DiariZen → VFTE identity).

    Online meetings get this from the bot; in-person has no bot, so capture posts it. The workspace is
    carried in the payload (in-person has no bot_invitation for Conclave to look it up from). `store_audio`
    (Task #30) is forwarded so Conclave can record the read-side player signal even when audio is dropped."""
    url = config.CONCLAVE_WEBHOOK_URL
    if not url:
        return
    import uuid
    from datetime import datetime, timezone

    import httpx
    payload = {"event_id": f"inperson-{uid}-{uuid.uuid4().hex[:8]}",
               "event_type": "meeting.completed",
               "api_version": "1.0",
               "created_at": datetime.now(timezone.utc).isoformat(),
               "data": {"meeting": {"platform": "inperson", "native_meeting_id": uid,
                                    "status": "completed", "workspace_id": workspace,
                                    "store_audio": store_audio}}}
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0)) as client:
            resp = await client.post(url.rstrip("/"), json=payload)
        log.info("meeting-completed → Conclave [uid=%s, %s]", uid, resp.status_code)
    except Exception as exc:  # noqa: BLE001
        log.warning("meeting-completed notify for uid=%s failed: %s", uid, exc)


# ── In-person reconnect/resume ────────────────────────────────────────────────────────────────────
# A mid-stream socket drop (1006/1001) does NOT end the meeting. The live session — diart pipeline
# state + the full audio buffer — is held in `_SESSIONS` keyed by uid; the client reconnects with the
# SAME uid within the grace window and resumes streaming into the same session, so a flaky transport
# never truncates a recording. Authoritative finalize (upload → meeting-completed webhook → DiariZen)
# fires on exactly one of: an explicit Stop (empty frame), or grace-expiry with no reconnect. A 4001
# cancel discards without finalizing. NOTE: a session is only durable while this process lives — a
# diart CRASH still orphans held sessions (that's the Conclave-side stuck-LIVE reaper's job, not this).
_RESUME_GRACE_SEC = float(os.environ.get("CAPTURE_INPERSON_RESUME_GRACE_SEC", "90"))


@dataclass
class _LiveInPerson:
    session: InPersonSession
    workspace: str
    store: bool
    sr: int
    gen: int = 0                       # bumped each (re)connect; for logging/debug of resumes
    detached_at: float | None = None   # time.monotonic() when the socket dropped; None while connected
    finalizing: bool = False
    started_at: float = field(default_factory=time.monotonic)  # first-connect wall time (session duration)


_SESSIONS: dict[str, _LiveInPerson] = {}
_SESSIONS_LOCK = asyncio.Lock()
# Live-recorder gauge: emitted every metrics flush (~5s) once the flusher runs, so the
# cockpit's "Recording now · app" reads len(_SESSIONS) — and its AGE says whether a 0 is
# "nobody recording" (fresh) or "diart down" (stale). Registration is idempotent.
metrics.register_gauge("diart", "active_sessions", lambda: float(len(_SESSIONS)))


@app.on_event("startup")
async def _start_metrics_flusher() -> None:
    """Start the metrics flusher at BOOT (not first-connect) so active_sessions is a
    continuous beat from process start — a dashboard '—' means diart is down, not idle."""
    metrics.ensure_flusher()


async def _finalize_inperson(uid: str, live: _LiveInPerson, *, already_flushed: bool) -> None:
    """Authoritative meeting-end for a held session: (flush diarizer) → upload audio → meeting-completed
    webhook → DiariZen post-pass. Idempotent per session via `finalizing`; always evicts from _SESSIONS."""
    async with _SESSIONS_LOCK:
        if live.finalizing:
            return
        live.finalizing = True
    session = live.session
    if not already_flushed:
        try:
            await run_in_threadpool(session.finish_diarize)
        except Exception:  # noqa: BLE001 — never let a flush error strand the upload
            log.exception("finish_diarize failed at grace-finalize [uid=%s]", uid)
    rec = session.recording()
    try:
        if live.store:
            await _upload_recording(rec, live.sr, uid)
        await _notify_meeting_completed(uid, live.workspace, live.store)
        trigger_postpass(rec, live.workspace, live.sr)
    finally:
        # Operator cockpit: total live session wall-duration (first connect → finalize),
        # a durable recording_stopped event, and the session's metric-state teardown.
        try:
            duration = time.monotonic() - live.started_at
            metrics.sample("diart", "session_duration_sec", duration, dims={"session": uid})
            metrics.event("recording_stopped", meta={"uid": uid, "duration_sec": round(duration, 1)},
                          workspace_id=live.workspace, origin="in_person", value_num=duration)
            metrics.session_ended(uid)
        except Exception:  # noqa: BLE001
            pass
        # Delete the ephemeral on-disk recording — the post-pass + upload already hold `rec` in RAM, so the
        # file is no longer needed. Runs regardless of the user's save choice (the consented copy is separate).
        try:
            session.cleanup_recording()
        except Exception:  # noqa: BLE001 — cleanup must never mask the finalize outcome
            pass
        async with _SESSIONS_LOCK:
            if _SESSIONS.get(uid) is live:
                _SESSIONS.pop(uid, None)


_REAPER_TICK = float(os.environ.get("CAPTURE_INPERSON_REAPER_TICK_SEC", "1.0"))
_REAPER_TASK: "asyncio.Task | None" = None


def _ensure_reaper() -> None:
    """Start the background session reaper once, lazily, on the running loop. Decoupling grace-finalize
    from the request task is what makes it robust: a dropped connection's endpoint task can be cancelled
    (client vanished / shutdown) before it could finalize, so a standalone reaper owns that job instead."""
    global _REAPER_TASK
    loop = asyncio.get_running_loop()
    if _REAPER_TASK is None or _REAPER_TASK.done() or _REAPER_TASK.get_loop() is not loop:
        _REAPER_TASK = asyncio.create_task(_session_reaper())


async def _reap_expired() -> None:
    """One reaper pass: finalize every held session whose reconnect grace has expired. Extracted so the
    grace-finalize is directly testable (the TestClient cancels request-spawned tasks, incl. the reaper)."""
    now = time.monotonic()
    due = []
    async with _SESSIONS_LOCK:
        for uid, live in list(_SESSIONS.items()):
            if (live.detached_at is not None and not live.finalizing
                    and now - live.detached_at >= _RESUME_GRACE_SEC):
                due.append((uid, live))
    for uid, live in due:
        log.info("in-person reaper: reconnect grace expired [uid=%s] — finalizing", uid)
        try:
            await _finalize_inperson(uid, live, already_flushed=False)
        except Exception:  # noqa: BLE001 — one bad session must not kill the reaper
            log.exception("reaper finalize failed [uid=%s]", uid)


async def _session_reaper() -> None:
    """Runs forever; cheap when idle. Finalizes held sessions past their reconnect grace each tick."""
    while True:
        await asyncio.sleep(_REAPER_TICK)
        await _reap_expired()


@app.websocket("/v1/inperson/stream")
async def inperson_stream(ws: WebSocket, uid: str, workspace: str = "default", token: str | None = None,
                          store_audio: str = "true"):
    """In-person single-mic session: int16 PCM 16 kHz frames in → speaker-attributed segments published.

    One person opens one mic and streams the room here. Each finalized diarization span is transcribed
    (NEAR Whisper) and published to Redis `transcription_segments` as `{...,"speaker":<local_speaker>}`,
    which Conclave's existing consumer ingests. An empty binary frame (or disconnect) = meeting-end →
    upload the recording to Conclave + fire the authoritative DiariZen post-pass. capture never identifies;
    VFTE names `local_speaker` downstream. Auth via header or ?token= (browsers can't set WS headers).
    """
    presented = token or ""
    hdr = ws.headers.get("authorization", "")
    if hdr.startswith("Bearer "):
        presented = hdr[len("Bearer "):]
    if not _check_token(presented):
        await ws.close(code=1008)
        return
    # Task #30: store-audio toggle (default ON). When false we never transmit the recording to
    # Conclave (don't even upload) — the transcript is still produced and finalize still fires.
    store = (store_audio or "true").lower() != "false"

    # Accept FIRST to complete the WS handshake immediately (building the diart pipeline before accept()
    # would stall the handshake and the browser would time the socket out).
    await ws.accept()

    # ── Resume-or-create ──────────────────────────────────────────────────────────────────────────
    # If a prior socket for this uid dropped and its session is still held awaiting reconnect, reuse it
    # (same diarizer state + audio buffer) so the recording continues seamlessly, and cancel its pending
    # grace-finalize. Otherwise start a fresh session.
    _ensure_reaper()   # background grace reaper (idempotent) — finalizes held sessions that never reconnect
    metrics.ensure_flusher()  # operator cockpit: periodic metrics flush (idempotent, no-op without Redis)
    metrics.set_context(os.environ.get("CAPTURE_POLICY"), os.environ.get("CAPTURE_RUN_ID"))  # Track 0: tag samples by policy/run
    async with _SESSIONS_LOCK:
        held = _SESSIONS.get(uid)
        if held is not None and not held.finalizing:
            held.gen += 1
            held.detached_at = None            # we're live again → cancel the pending reaper grace
            live, resumed = held, True
            metrics.incr("ws_reconnects")
        else:
            live, resumed = None, False
    if resumed:
        session, sr, my_gen = live.session, live.sr, live.gen
        log.info("in-person RESUME [uid=%s] (gen=%d)", uid, my_gen)
    else:
        try:
            _cs = time.monotonic()
            diarizer = build_diarizer()
            metrics.sample("diart", "cold_start_ms", (time.monotonic() - _cs) * 1000.0)
        except DiarizerUnavailable:
            await ws.close(code=1011)
            return
        sr = config.TARGET_SAMPLE_RATE
        # Transcriber shares the diarizer's session when CAPTURE_TRANSCRIBER=deepgram (text from the
        # same live stream); otherwise a standalone NEAR Whisper client. Falls back to NEAR if a
        # deepgram transcriber is misconfigured, so a bad flag never kills the live session.
        try:
            asr = build_transcriber(diarizer)
        except RuntimeError as exc:
            log.warning("in-person: %s — falling back to NEAR Whisper", exc)
            asr = NearWhisperTranscriber()
        session = InPersonSession(diarizer=diarizer, asr=asr,
                                  publisher=RedisPublisher(), uid=uid, workspace=workspace, sample_rate=sr)
        await run_in_threadpool(session.start)
        live = _LiveInPerson(session=session, workspace=workspace, store=store, sr=sr)
        my_gen = live.gen
        async with _SESSIONS_LOCK:
            _SESSIONS[uid] = live
        # Fresh session (not a resume): register for per-session metric attribution and
        # record the durable start event ("recordings started today" incl. abandoned ones).
        metrics.session_started(uid, workspace)
        metrics.event("recording_started", meta={"uid": uid}, workspace_id=workspace, origin="in_person")

    async def _safe_send(payload) -> bool:
        """Best-effort send. A dropped/closed socket must NEVER crash the handler:
        if send raises (e.g. 'websocket.send after close' when the client/gateway
        drops mid-stream), we return False and still finalize below — otherwise a
        transient WS drop skips upload+DiariZen and the whole recording is lost."""
        try:
            await ws.send_json(payload)
            return True
        except (RuntimeError, WebSocketDisconnect, ConnectionError):
            return False

    # ── Producer / consumer split — the fix for the ~60-70s prod WS drop ──────────────────────────
    # PROBLEM: doing diarize→ASR→publish inline in the read loop meant the reader stopped draining the
    # socket for as long as NEAR Whisper took (20s+). Behind the Phala gateway (a reverse proxy that won't
    # hold a WS whose backend has stalled), that lag aged the connection out around a minute. Locally it
    # survived only because localhost tolerates a stalled reader; the gateway does not.
    # FIX: the READER does only fast, lossless work per frame — buffer the audio + diarize — then hands
    # each finalized span to `span_q` and immediately reads the next frame. It NEVER awaits ASR, so the
    # socket is always drained at realtime and can't age out. A SEPARATE consumer task runs the slow ASR
    # off to the side. The live transcript is therefore best-effort: if ASR falls behind and the queue
    # fills, the OLDEST un-transcribed spans are dropped to keep the preview current — NOTHING is lost,
    # because the full audio is buffered and DiariZen re-transcribes it authoritatively at meeting-end.
    span_q: asyncio.Queue = asyncio.Queue(maxsize=_SPAN_QUEUE_MAX)

    async def _asr_consumer() -> None:
        """Drain diarized spans → ASR (slow, off the reader) → publish + best-effort live send.
        `None` is the stop sentinel enqueued at finalize once all trailing spans are queued."""
        while True:
            span = await span_q.get()
            try:
                if span is None:
                    return
                seg = await run_in_threadpool(session.transcribe_and_publish, span)
                if seg is not None:
                    await _safe_send(seg)           # live preview to the client (best-effort)
            finally:
                span_q.task_done()

    def _enqueue(span) -> None:
        """Non-blocking hand-off. If ASR is behind and the queue is full, evict the OLDEST un-transcribed
        span (keep the preview current) rather than block the reader — blocking would re-stall the socket
        and reintroduce the exact drop we're fixing."""
        try:
            span_q.put_nowait(span)
        except asyncio.QueueFull:
            try:
                span_q.get_nowait()
                span_q.task_done()
            except asyncio.QueueEmpty:
                pass
            try:
                span_q.put_nowait(span)
            except asyncio.QueueFull:
                pass

    async def _stop_consumer() -> None:
        """Cancel the ASR task and await its unwind (suppress the cancellation)."""
        asr_task.cancel()
        try:
            await asr_task
        except asyncio.CancelledError:
            pass

    asr_task = asyncio.create_task(_asr_consumer())

    # #29b — DIARIZE is decoupled off the reader too (not just ASR). The reader only buffers the recording
    # + queues each frame here; THIS consumer runs diart. At RTF>1 it falls behind (audio_q grows) but the
    # READER never does, so the socket is always drained at realtime → the Phala gateway can't kill it and
    # the reconnect storm can't start. audio_q is UNBOUNDED so the streaming diarizer always sees
    # contiguous audio (dropping frames would corrupt its speaker state).
    audio_q: asyncio.Queue = asyncio.Queue()
    # RTF warm-up guard: the FIRST diarize call of a fresh session pays lazy graph/JIT init
    # on top of compute, skewing the first flush window high (cold_start_ms already reports
    # model build separately). Resumed sessions are already warm.
    rtf_warm = resumed

    async def _diarize_consumer() -> None:
        """Drain buffered audio → diarize (off the reader) → hand spans to the ASR consumer.
        `None` = stop sentinel enqueued at finalize."""
        nonlocal rtf_warm
        while True:
            item = await audio_q.get()
            try:
                if item is None:
                    return
                chunk, t_arrival = item
                # Operator cockpit (cheap in-memory notes), all session-keyed:
                #   buffered_audio_sec = audio still awaiting diarize (grows at RTF>1);
                #   RTF = diarize wall-time / chunk audio-seconds (duration-weighted at flush);
                #   lag  = arrival→diarized latency (queue wait + in-flight compute) — the
                #          honest "how far behind live are we", noted AFTER the call.
                chunk_sec = len(chunk) / sr if sr else 0.0
                metrics.note_buffered(audio_q.qsize() * chunk_sec, session=uid)
                _t0 = time.monotonic()
                spans = await run_in_threadpool(session.diarize_only, chunk)
                if chunk_sec > 0:
                    if rtf_warm:
                        # compute-time + audio-seconds separately; RTF is duration-weighted at
                        # flush (immune to frame-vs-step size — the old /chunk_sec 2× over-reported).
                        metrics.note_rtf(time.monotonic() - _t0, chunk_sec, session=uid)
                    else:
                        rtf_warm = True
                metrics.note_chunk_latency(time.monotonic() - t_arrival, session=uid)
                for span in spans:
                    _enqueue(span)
            finally:
                audio_q.task_done()

    async def _stop_diarize() -> None:
        diarize_task.cancel()
        try:
            await diarize_task
        except asyncio.CancelledError:
            pass

    diarize_task = asyncio.create_task(_diarize_consumer())

    cancelled = False
    stopped = False
    try:
        while True:
            frame = await ws.receive_bytes()
            if not frame:                          # empty frame = explicit meeting-end (Stop)
                stopped = True
                break
            chunk = np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768.0
            # FAST path ONLY: buffer the recording (O(1)) + hand the frame to the diarize consumer.
            # Neither diarize NOR ASR runs on this loop now, so it returns to receive_bytes() immediately
            # and the socket is drained at realtime no matter how slow diarize is (#29b).
            session.append_recording(chunk)
            audio_q.put_nowait((chunk, time.monotonic()))   # arrival-stamped → true lag downstream
    except WebSocketDisconnect as exc:
        # 4001 = deliberate client cancel → discard. Any other close (1006/1001) is a mid-stream DROP.
        if exc.code == CANCEL_CLOSE_CODE:
            cancelled = True
    finally:
        # SYNCHRONOUS + cancel-safe. On anything but an explicit Stop, stop this connection's ASR and
        # record the outcome NOW — this runs even if the endpoint task is being cancelled (client vanished
        # / shutdown), where the code after this block would never execute. A DROP marks the session
        # detached (the reaper resumes-or-finalizes it); a 4001 cancel discards it. No await → uninterruptible.
        if not stopped:
            asr_task.cancel()
            diarize_task.cancel()
            if _SESSIONS.get(uid) is live and not live.finalizing:
                if cancelled:
                    _SESSIONS.pop(uid, None)
                    metrics.event("recording_stopped", meta={"uid": uid, "reason": "cancelled"},
                                  workspace_id=live.workspace, origin="in_person")
                    metrics.session_ended(uid)
                    try:
                        live.session.cleanup_recording()   # 4001 discard → delete the ephemeral recording now
                    except Exception:  # noqa: BLE001 — never let cleanup crash the uninterruptible teardown
                        pass
                else:
                    live.detached_at = time.monotonic()
                    metrics.incr("ws_drops")

    if cancelled:
        log.info("in-person stream canceled by client [uid=%s] — skipping finalize", uid)
        return
    if not stopped:
        # MID-STREAM DROP: session is now detached in _SESSIONS. A reconnect (same uid) resumes it; if
        # none arrives, the reaper finalizes it after the grace window. This makes a flaky transport non-fatal.
        log.info("in-person DROP [uid=%s] — held %.0fs for reconnect (reaper finalizes if none)",
                 uid, _RESUME_GRACE_SEC)
        return

    # ── EXPLICIT STOP (empty frame): drain the DIARIZE backlog, then the ASR backlog, each best-effort
    #    for a bounded window. The recording is already complete (append_recording buffered it at
    #    realtime), so we never make Stop wait minutes on a behind live pipeline — DiariZen re-diarizes
    #    the full audio authoritatively. Then fire the authoritative finalize. ──
    await audio_q.put(None)                          # no more audio → let the diarize consumer drain
    try:
        await asyncio.wait_for(diarize_task, timeout=_FINALIZE_DRAIN_SEC)
    except asyncio.TimeoutError:
        await _stop_diarize()                        # diarize still behind — DiariZen has the full audio
    for span in await run_in_threadpool(session.finish_diarize):
        _enqueue(span)
    await span_q.put(None)                           # tell the ASR consumer to stop once the queue drains
    try:
        await asyncio.wait_for(asr_task, timeout=_FINALIZE_DRAIN_SEC)
    except asyncio.TimeoutError:
        await _stop_consumer()                      # ASR still behind — drop the tail (DiariZen has it)
    await _finalize_inperson(uid, live, already_flushed=True)
    await _safe_send({"type": "done", "uid": uid})
    try:
        await ws.close()
    except Exception:  # noqa: BLE001 — already closed / dropped
        pass
