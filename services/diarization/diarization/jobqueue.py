"""Redis-Streams job-queue — DiariZen worker's consumer side (Task #16).

The producer (Conclave `connectors/jobs/queue.py`) submits diarize jobs onto the ``diarize_jobs``
stream and a ``jobs:{id}`` status hash. This module is the *consumer* half the GPU worker uses:
claim new entries (``XREADGROUP >``), reclaim a crashed worker's stale pending entries
(``XAUTOCLAIM``), bump the per-job attempt count, dead-letter past the cap, and ack.

It deliberately mirrors Conclave's queue core so the two repos agree on the wire contract
(stream/group/hash names, the JSON ``payload`` field). The Redis client is passed in — production
passes a real client (`redis.from_url(config.REDIS_URL)`), tests pass ``fakeredis``. Everything is
``decode_responses=True`` (strings in/out).
"""
from __future__ import annotations

import logging
import time

from diarization import config

log = logging.getLogger("capture-diarization.jobqueue")


def _job_key(job_id: str) -> str:
    return f"jobs:{job_id}"


def get_client():
    """Real Redis client (lazy import). None if no REDIS_URL — worker mode then can't run."""
    if not config.REDIS_URL:
        return None
    import redis

    # socket_keepalive + health_check_interval keep the connection alive over an
    # SSH reverse tunnel (idle blocking reads otherwise go stale → jobs never
    # deliver). health_check pings on reuse and reconnects a dead socket.
    return redis.from_url(
        config.REDIS_URL,
        decode_responses=True,
        socket_keepalive=True,
        health_check_interval=30,
    )


def ensure_group(client, *, stream: str = None, group: str = None) -> None:
    import redis

    stream = stream or config.DIARIZE_JOBS_STREAM
    group = group or config.DIARIZE_JOBS_GROUP
    try:
        client.xgroup_create(stream, group, id="0", mkstream=True)
    except redis.exceptions.ResponseError as e:
        if "BUSYGROUP" not in str(e):
            raise


def _flatten(resp) -> list[tuple[str, dict]]:
    out: list[tuple[str, dict]] = []
    for _key, messages in resp or []:
        for msg_id, fields in messages:
            if fields:
                out.append((msg_id, fields))
    return out


def read_new(client, *, consumer: str = None, stream: str = None, group: str = None,
             count: int = 8, block_ms: int = None) -> list[tuple[str, dict]]:
    stream = stream or config.DIARIZE_JOBS_STREAM
    group = group or config.DIARIZE_JOBS_GROUP
    consumer = consumer or config.DIARIZE_JOBS_CONSUMER
    block_ms = config.DIARIZE_JOBS_BLOCK_MS if block_ms is None else block_ms
    resp = client.xreadgroup(group, consumer, {stream: ">"}, count=count, block=block_ms)
    return _flatten(resp)


def reclaim_stale(client, *, consumer: str = None, stream: str = None, group: str = None,
                  count: int = 8, min_idle_ms: int = None) -> list[tuple[str, dict]]:
    stream = stream or config.DIARIZE_JOBS_STREAM
    group = group or config.DIARIZE_JOBS_GROUP
    consumer = consumer or config.DIARIZE_JOBS_CONSUMER
    idle = config.DIARIZE_JOBS_RECLAIM_IDLE_MS if min_idle_ms is None else min_idle_ms
    res = client.xautoclaim(stream, group, consumer, idle, "0-0", count=count)
    claimed = res[1] if len(res) >= 2 else []
    return _flatten([(stream, claimed)])


def ack(client, msg_id: str, *, stream: str = None, group: str = None) -> None:
    stream = stream or config.DIARIZE_JOBS_STREAM
    group = group or config.DIARIZE_JOBS_GROUP
    client.xack(stream, group, msg_id)


def incr_attempts(client, job_id: str) -> int:
    return int(client.hincrby(_job_key(job_id), "attempts", 1))


def set_status(client, job_id: str, status: str, **extra) -> None:
    mapping = {"status": status, "updated_at": str(time.time())}
    mapping.update({k: str(v) for k, v in extra.items()})
    client.hset(_job_key(job_id), mapping=mapping)


def dead_letter(client, msg_id: str, fields: dict, job_id: str, *, error: str = "",
                stream: str = None, group: str = None) -> None:
    stream = stream or config.DIARIZE_JOBS_STREAM
    group = group or config.DIARIZE_JOBS_GROUP
    client.xadd(f"{stream}:dead", {**fields, "error": error[:300]})
    if job_id:
        set_status(client, job_id, "failed", error=error[:300])
    ack(client, msg_id, stream=stream, group=group)
