"""Capture-side infra metrics → Conclave (operator cockpit).

Aggregates live-diart signals IN-PROCESS (RTF, lag, WS churn, ASR latency) and
publishes compact summaries to the `capture_metrics` Redis stream every few
seconds; Conclave's `metrics_consumer` forwards them to the web2 analytics DB.

**Performance contract:** the per-chunk hot path only does a couple of arithmetic
ops (`note_rtf`/`note_lag` append to a small in-memory window). The Redis XADD
happens on a periodic flush task (every ~5 s), off the audio/WS loop, via
`asyncio.to_thread`. No-op when `REDIS_URL` is unset (like the segment publisher).

Wire format (one `payload` JSON field per entry):
    sample: {"kind":"sample","source":"diart","metric":"rtf","value":0.83,"dims":{...}}
    event:  {"kind":"event","event_type":"ws_drop","meta":{...}}
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import statistics
import time
from threading import Lock

from diarization import config

log = logging.getLogger(__name__)

STREAM = os.environ.get("CAPTURE_METRICS_STREAM", "capture_metrics")
FLUSH_SEC = float(os.environ.get("CAPTURE_METRICS_FLUSH_SEC", "5"))

_lock = Lock()
_rtf: list[float] = []
_lag: list[float] = []
_asr_ms: list[float] = []
_counters: dict[str, int] = {}
_discrete: list[dict] = []  # one-off samples/events already in wire shape

_flusher: "asyncio.Task | None" = None
_client = None

# Per-experiment tagging (Track 0 policy layer): stamped onto emitted samples' `dims` so a metric
# curve is attributable to its policy/run cell. Populated once per session from the sourced policy env.
_ctx: dict = {}


def set_context(policy: str | None = None, run: str | None = None) -> None:
    """Set the policy/run tags stamped onto every emitted sample lacking its own dims."""
    if policy:
        _ctx["policy"] = policy
    if run:
        _ctx["run"] = run


def enabled() -> bool:
    return bool(config.REDIS_URL)


# ── hot-path note functions (O(1), never raise) ──────────────────────────────

def note_rtf(rtf: float) -> None:
    if not enabled():
        return
    try:
        with _lock:
            _rtf.append(float(rtf))
    except Exception:  # noqa: BLE001
        pass


def note_lag(seconds: float) -> None:
    if not enabled():
        return
    try:
        with _lock:
            _lag.append(float(seconds))
    except Exception:  # noqa: BLE001
        pass


def note_asr_latency(ms: float) -> None:
    if not enabled():
        return
    try:
        with _lock:
            _asr_ms.append(float(ms))
    except Exception:  # noqa: BLE001
        pass


def incr(counter: str, n: int = 1) -> None:
    if not enabled():
        return
    try:
        with _lock:
            _counters[counter] = _counters.get(counter, 0) + n
    except Exception:  # noqa: BLE001
        pass


def sample(source: str, metric: str, value: float, dims: dict | None = None) -> None:
    """A one-off (infrequent) sample — session duration, cold-start. Queued for flush."""
    if not enabled():
        return
    try:
        with _lock:
            _discrete.append({"kind": "sample", "source": source, "metric": metric,
                              "value": float(value), "dims": dims})
    except Exception:  # noqa: BLE001
        pass


def event(event_type: str, meta: dict | None = None) -> None:
    if not enabled():
        return
    try:
        with _lock:
            _discrete.append({"kind": "event", "event_type": event_type, "meta": meta})
    except Exception:  # noqa: BLE001
        pass


# ── periodic flush (off the hot path) ────────────────────────────────────────

def _pctl(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    k = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return s[k]


def _drain_window() -> list[dict]:
    """Snapshot + reset the aggregation window. Returns wire-shaped messages."""
    with _lock:
        rtf, lag, asr = _rtf[:], _lag[:], _asr_ms[:]
        counters = dict(_counters)
        discrete = _discrete[:]
        _rtf.clear(); _lag.clear(); _asr_ms.clear()
        _counters.clear(); _discrete.clear()

    msgs: list[dict] = list(discrete)
    if rtf:
        msgs.append({"kind": "sample", "source": "diart", "metric": "rtf", "value": _pctl(rtf, 50)})
        msgs.append({"kind": "sample", "source": "diart", "metric": "rtf_p95", "value": _pctl(rtf, 95)})
        msgs.append({"kind": "sample", "source": "diart", "metric": "rtf_max", "value": max(rtf)})
    if lag:
        msgs.append({"kind": "sample", "source": "diart", "metric": "lag_sec", "value": max(lag)})
        msgs.append({"kind": "sample", "source": "diart", "metric": "lag_mean_sec",
                     "value": statistics.fmean(lag)})
    if asr:
        msgs.append({"kind": "sample", "source": "asr", "metric": "latency_ms", "value": _pctl(asr, 50)})
        msgs.append({"kind": "sample", "source": "asr", "metric": "latency_p95_ms", "value": _pctl(asr, 95)})
    for name, n in counters.items():
        msgs.append({"kind": "sample", "source": "diart", "metric": name, "value": float(n)})
    # Track 0: stamp the per-policy/run context onto every sample that lacks its own dims (so a sweep
    # cell's curve is attributable). An already-tagged sample keeps its own dims (no cross-run leakage).
    if _ctx:
        for m in msgs:
            if m.get("kind") == "sample" and not m.get("dims"):
                m["dims"] = dict(_ctx)
    return msgs


def _publish_batch(msgs: list[dict]) -> None:
    """Blocking XADD of the batch (runs in a worker thread). Never raises past here."""
    global _client
    if not msgs:
        return
    try:
        if _client is None:
            import redis  # lazy

            _client = redis.from_url(config.REDIS_URL, decode_responses=True)
        pipe = _client.pipeline()
        for m in msgs:
            pipe.xadd(STREAM, {"payload": json.dumps(m)}, maxlen=100_000, approximate=True)
        pipe.execute()
    except Exception as exc:  # noqa: BLE001 — metrics must never break the service
        log.warning("capture metrics publish failed: %s", exc)


async def _flush_once() -> None:
    msgs = _drain_window()
    if msgs:
        await asyncio.to_thread(_publish_batch, msgs)


async def _loop() -> None:
    while True:
        try:
            await asyncio.sleep(FLUSH_SEC)
        except asyncio.CancelledError:
            await _flush_once()  # final drain
            return
        try:
            await _flush_once()
        except Exception:  # noqa: BLE001
            log.warning("capture metrics flush tick failed", exc_info=True)


def ensure_flusher() -> None:
    """Lazily start the flush loop on the running loop (idempotent). No-op if disabled."""
    global _flusher
    if not enabled():
        return
    if _flusher is not None and not _flusher.done():
        return
    try:
        _flusher = asyncio.get_running_loop().create_task(_loop())
    except RuntimeError:
        pass


def now() -> float:
    return time.monotonic()
