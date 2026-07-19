"""DiariZen job-queue worker (Task #16) — durable, GPU-side diarization consumer.

Replaces the blocking POST /diarize call Conclave held open for ~6 minutes. The worker pulls a job
from the ``diarize_jobs`` Redis stream, fetches the recording by reference (Conclave's service-token
audio endpoint — audio-by-reference, never bytes through Redis), runs the configured engine
(`CAPTURE_DIARIZER=diarizen` on the GPU box), and POSTs ``{job_id, segments}`` back to the job's
callback_url. Crash-safe: a job that isn't acked stays pending and is reclaimed (``XAUTOCLAIM``);
past `max_attempts` it's dead-lettered. The GPU box stays stateless — every job lives in Redis.

`process_job` is the unit the tests drive (fakeredis + MockDiarizer + fake fetch/post), so the whole
claim → fetch → diarize → callback → ack path is verified with no GPU and no network.

Run:  CAPTURE_DIARIZER=diarizen REDIS_URL=… python worker.py   (or `python -m worker`)
"""
from __future__ import annotations

import json
import logging
import threading
import time

from diarization import config, jobqueue
from diarization.audio import decode_to_mono
from diarization.diarize_only import run_diarize
from diarization.factory import build_diarizer

log = logging.getLogger("capture-diarization.worker")


# ── audio fetch + result callback (injectable for tests) ────────────────────

def fetch_audio(audio_ref: str) -> bytes:
    """GET the recording from Conclave's service-token-gated audio endpoint."""
    import httpx

    headers = {"Authorization": f"Bearer {config.AUDIO_FETCH_TOKEN}"} if config.AUDIO_FETCH_TOKEN else {}
    resp = httpx.get(audio_ref, headers=headers, timeout=config.AUDIO_FETCH_TIMEOUT)
    resp.raise_for_status()
    return resp.content


def post_result(callback_url: str, job_id: str, segments: list[dict], authoritative: bool,
                elapsed: float | None = None, timings: dict | None = None,
                audio_sec: float | None = None) -> None:
    """POST the diarization result back to Conclave's /api/diarize/result callback."""
    import httpx

    headers = {"Authorization": f"Bearer {config.RESULT_CALLBACK_TOKEN}"} if config.RESULT_CALLBACK_TOKEN else {}
    body = {"job_id": job_id, "segments": segments, "authoritative": authoritative}
    if elapsed is not None:
        body["elapsed"] = elapsed  # operator cockpit: per-clip diarization time
    if timings:
        body["timings"] = timings  # POSTPASS-TIMING-WATERFALL: per-stage seconds for the cockpit
    if audio_sec is not None:
        # TRUE decoded clip duration — Conclave's rtf denominator. Last-segment end (its old
        # fallback) under-reports on trailing silence and is None when no segment survives.
        body["audio_sec"] = audio_sec
    resp = httpx.post(callback_url, headers=headers, json=body, timeout=60.0)
    resp.raise_for_status()


def _stage_timings(enqueued_at, *, fetch_sec: float, decode_sec: float, diarize_sec: float,
                   claim_wall: float) -> dict:
    """Assemble the post-pass timing waterfall (seconds). fetch/decode/diarize are monotonic durations
    (single-clock, exact). ``queue_wait_sec`` needs the producer's epoch ``enqueued_at`` and is a
    cross-machine subtraction (worker claim_wall − Conclave enqueued_at) → relies on NTP; clamped ≥0 and
    omitted if the producer didn't stamp it (old Conclave). Never raises."""
    t = {"fetch_sec": round(fetch_sec, 3), "decode_sec": round(decode_sec, 3),
         "diarize_sec": round(diarize_sec, 3)}
    try:
        if enqueued_at is not None:
            t["queue_wait_sec"] = round(max(0.0, claim_wall - float(enqueued_at)), 3)
    except (TypeError, ValueError):
        pass  # malformed enqueued_at → just omit queue_wait, keep the durations
    return t


def _gpu_sample() -> dict | None:
    """Best-effort GPU telemetry via nvidia-smi (operator cockpit). None if unavailable."""
    import shutil
    import subprocess

    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3,
        ).stdout.strip().splitlines()
        if not out:
            return None
        util, used, total, temp = (x.strip() for x in out[0].split(","))
        return {"util_pct": float(util), "vram_used_mb": float(used),
                "vram_total_mb": float(total), "temp_c": float(temp)}
    except Exception:  # noqa: BLE001 — telemetry must never break a heartbeat
        return None


# ── one job ─────────────────────────────────────────────────────────────────

def process_job(fields: dict, *, client, msg_id: str, diarizer=None,
                fetch=fetch_audio, post=post_result) -> str:
    """Run ONE diarize job end-to-end. Returns "done" | "failed" | "skipped".

    Bumps the attempt count first; past `max_attempts` the job is dead-lettered + acked (so it stops
    cycling). On any exception the message is left UN-acked → it stays pending and a later reclaim
    re-runs it (no lost job). Acks only on a clean success.
    """
    job_id = fields.get("job_id")
    payload = json.loads(fields.get("payload") or "{}")
    audio_ref = payload.get("audio_ref")
    callback_url = payload.get("callback_url")
    workspace = payload.get("workspace") or "post"
    authoritative = str(payload.get("authoritative", "1")) == "1"

    if job_id:
        attempts = jobqueue.incr_attempts(client, job_id)
        if attempts > config.DIARIZE_JOBS_MAX_ATTEMPTS:
            log.warning("worker: job %s exceeded %d attempts — dead-lettering",
                        job_id, config.DIARIZE_JOBS_MAX_ATTEMPTS)
            jobqueue.dead_letter(client, msg_id, fields, job_id, error="max attempts exceeded")
            return "failed"
        jobqueue.set_status(client, job_id, "processing")

    if not audio_ref or not callback_url:
        log.warning("worker: job %s missing audio_ref/callback_url — skipping", job_id)
        if job_id:
            jobqueue.set_status(client, job_id, "failed", error="missing audio_ref/callback_url")
        jobqueue.ack(client, msg_id)
        return "skipped"

    # fetch → decode → diarize → callback. Any raise leaves the entry pending for reclaim.
    # POSTPASS-TIMING-WATERFALL: time each stage (monotonic durations) + queue_wait (epoch vs enqueued_at).
    claim_wall = time.time()
    tf = time.monotonic()
    audio_bytes = fetch(audio_ref)
    td = time.monotonic()
    audio = decode_to_mono(audio_bytes)
    diar = diarizer or build_diarizer(mode="batch")
    t0 = time.monotonic()
    transcript = run_diarize(audio, workspace, diarizer=diar)
    diarize_sec = time.monotonic() - t0
    segments = transcript.get("segments", [])
    timings = _stage_timings(payload.get("enqueued_at"), fetch_sec=td - tf,
                             decode_sec=t0 - td, diarize_sec=diarize_sec, claim_wall=claim_wall)
    post(callback_url, job_id, segments, authoritative, round(diarize_sec, 3), timings,
         round(audio.size / float(config.TARGET_SAMPLE_RATE), 3))

    if job_id:
        jobqueue.set_status(client, job_id, "done", segments=len(segments),
                            elapsed=round(diarize_sec, 3))
    jobqueue.ack(client, msg_id)
    log.info("worker: job %s done (%d segs, diarize %.1fs, timings %s)", job_id, len(segments),
             diarize_sec, timings)
    return "done"


# ── poll loop ───────────────────────────────────────────────────────────────

def poll_once(client, *, diarizer=None, fetch=fetch_audio, post=post_result) -> int:
    """One reclaim+read tick. Returns #messages handled. A handler raise is swallowed (left pending)."""
    handled = 0
    for msg_id, fields in jobqueue.reclaim_stale(client):
        try:
            process_job(fields, client=client, msg_id=msg_id, diarizer=diarizer, fetch=fetch, post=post)
        except Exception:  # noqa: BLE001 — un-acked, reclaimed again next tick
            log.exception("worker: reclaimed job %s failed", fields.get("job_id"))
        handled += 1
    for msg_id, fields in jobqueue.read_new(client):
        try:
            process_job(fields, client=client, msg_id=msg_id, diarizer=diarizer, fetch=fetch, post=post)
        except Exception:  # noqa: BLE001 — left pending; a later tick reclaims + retries it
            log.exception("worker: job %s failed", fields.get("job_id"))
        handled += 1
    return handled


def run_worker() -> None:  # pragma: no cover — the live loop; the unit-tested path is process_job/poll_once
    logging.basicConfig(level=logging.INFO)
    client = jobqueue.get_client()
    if client is None:
        log.error("worker: REDIS_URL unset — nothing to consume")
        return
    jobqueue.ensure_group(client)
    log.info("worker: draining %s as %s/%s (engine=%s)", config.DIARIZE_JOBS_STREAM,
             config.DIARIZE_JOBS_GROUP, config.DIARIZE_JOBS_CONSUMER, config.DIARIZATION_ENGINE)
    while True:
        try:
            poll_once(client)
        except KeyboardInterrupt:
            break
        except Exception as e:  # noqa: BLE001 — keep the loop alive across blips
            log.warning("worker: poll error (%s) — retrying", e)
            time.sleep(1)


# ── HTTP-fronted claim transport (Option A: off-CVM GPU worker, outbound :443 only) ──────────────

def http_claim(base_url: str, *, consumer: str) -> dict | None:
    """Claim the next job from Conclave's HTTP-fronted queue. None when the queue is empty (204)."""
    import httpx

    headers = {"Authorization": f"Bearer {config.DIARIZE_CLAIM_TOKEN}"} if config.DIARIZE_CLAIM_TOKEN else {}
    resp = httpx.post(f"{base_url.rstrip('/')}/claim", headers=headers, json={"consumer": consumer},
                      timeout=config.DIARIZE_CLAIM_TIMEOUT)
    if resp.status_code == 204:
        return None
    resp.raise_for_status()
    return resp.json()


def http_heartbeat(base_url: str, job_id: str, gpu: dict | None = None) -> None:
    """Extend a claimed job's lease (best-effort — a missed beat just risks an earlier reclaim).

    Piggybacks a GPU sample (util/VRAM/temp) for the operator cockpit when available; the
    Conclave heartbeat endpoint accepts it optionally (legacy empty-body beats still work)."""
    import httpx

    headers = {"Authorization": f"Bearer {config.DIARIZE_CLAIM_TOKEN}"} if config.DIARIZE_CLAIM_TOKEN else {}
    httpx.post(f"{base_url.rstrip('/')}/{job_id}/heartbeat", headers=headers,
               json={"gpu": gpu} if gpu else None,
               timeout=config.DIARIZE_CLAIM_TIMEOUT)


def process_http_job(job: dict, *, base_url: str, diarizer=None, fetch=fetch_audio,
                     post=post_result, heartbeat=http_heartbeat) -> str:
    """Run ONE already-claimed job (HTTP mode). Returns "done" | "skipped".

    No Redis on this side: the server bumped attempts + marked processing at claim time and acks on
    the result POST. A raise here propagates → the caller logs it and the server-side reclaimer
    re-offers the job (its lease goes idle once the heartbeats stop). A background thread heartbeats
    the lease during the (long, GPU-bound) diarize so the reclaimer won't double-offer a live job.
    """
    job_id = job.get("job_id")
    payload = job.get("payload") or {}
    audio_ref = payload.get("audio_ref")
    callback_url = payload.get("callback_url")
    workspace = payload.get("workspace") or "post"
    authoritative = str(payload.get("authoritative", "1")) == "1"

    if not audio_ref or not callback_url:
        log.warning("worker(http): job %s missing audio_ref/callback_url — skipping", job_id)
        return "skipped"

    stop = threading.Event()

    def _beat() -> None:
        while not stop.wait(config.DIARIZE_HEARTBEAT_SEC):
            try:
                heartbeat(base_url, job_id, _gpu_sample())
            except Exception:  # noqa: BLE001 — a dropped beat is non-fatal (worst case: early reclaim)
                log.debug("worker(http): heartbeat failed for %s", job_id)

    beat = threading.Thread(target=_beat, daemon=True)
    beat.start()
    # POSTPASS-TIMING-WATERFALL: same per-stage timing as the Redis path.
    claim_wall = time.time()
    tf = time.monotonic()
    try:
        audio_bytes = fetch(audio_ref)
        td = time.monotonic()
        audio = decode_to_mono(audio_bytes)
        diar = diarizer or build_diarizer(mode="batch")
        t0 = time.monotonic()
        transcript = run_diarize(audio, workspace, diarizer=diar)
        diarize_sec = time.monotonic() - t0
        segments = transcript.get("segments", [])
        timings = _stage_timings(payload.get("enqueued_at"), fetch_sec=td - tf,
                                 decode_sec=t0 - td, diarize_sec=diarize_sec, claim_wall=claim_wall)
        post(callback_url, job_id, segments, authoritative, round(diarize_sec, 3), timings,
             round(audio.size / float(config.TARGET_SAMPLE_RATE), 3))  # server xacks
        log.info("worker(http): job %s done (%d segs, diarize %.1fs, timings %s)", job_id,
                 len(segments), diarize_sec, timings)
        return "done"
    finally:
        stop.set()


def run_http_worker() -> None:  # pragma: no cover — the live loop; process_http_job is the tested unit
    logging.basicConfig(level=logging.INFO)
    base = config.DIARIZE_JOBS_BASE_URL
    consumer = config.DIARIZE_JOBS_CONSUMER
    log.info("worker(http): claiming from %s as %s (engine=%s)", base, consumer,
             config.DIARIZATION_ENGINE)
    while True:
        try:
            job = http_claim(base, consumer=consumer)
        except KeyboardInterrupt:
            break
        except Exception as e:  # noqa: BLE001 — claim is over a flaky :443 proxy; retry with a gap
            log.warning("worker(http): claim error (%s) — retrying", e)
            time.sleep(config.DIARIZE_CLAIM_POLL_SEC)
            continue
        if not job:
            time.sleep(config.DIARIZE_CLAIM_POLL_SEC)
            continue
        try:
            process_http_job(job, base_url=base)
        except KeyboardInterrupt:
            break
        except Exception:  # noqa: BLE001 — left un-acked server-side → reclaimed + retried later
            log.exception("worker(http): job %s failed — left for server reclaim", job.get("job_id"))


def main() -> None:  # pragma: no cover
    """HTTP-claim mode when CAPTURE_DIARIZE_JOBS_BASE_URL is set, else direct-Redis mode."""
    if config.DIARIZE_JOBS_BASE_URL:
        run_http_worker()
    else:
        run_worker()


if __name__ == "__main__":  # pragma: no cover
    main()
