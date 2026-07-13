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
# RTF is reported over a ROLLING window (smooth, updated every flush) — 10 s reads far cleaner than a
# per-5 s-flush number that jitters with speech density.
RTF_WINDOW_SEC = float(os.environ.get("CAPTURE_RTF_WINDOW_SEC", "10"))

_lock = Lock()
_rtf: list[tuple[float, float, float]] = []   # (t_monotonic, diarize_compute_sec, audio_sec)
_cgroup_prev: "tuple[int, float] | None" = None   # (cpu.usage_usec, wall_monotonic) — for per-container CPU%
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

def note_rtf(compute_sec: float, audio_sec: float) -> None:
    """Record one diarize call's wall-time + the audio it consumed. RTF is computed DURATION-WEIGHTED at
    flush (Σcompute/Σaudio over the rolling window), NOT per-call — so it's immune to the WS-frame-vs-step
    size mismatch (no 2× inflation) and to buffering calls (which add ~0 compute AND their audio, so they
    average in correctly instead of showing up as spurious rtf≈0)."""
    if not enabled():
        return
    try:
        with _lock:
            _rtf.append((time.monotonic(), float(compute_sec), float(audio_sec)))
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


def _rtf_samples(entries: list[tuple[float, float, float]]) -> list[dict]:
    """Wire-shaped RTF samples from rolling `(t_monotonic, compute_sec, audio_sec)` entries. PURE →
    unit-testable. `rtf` = Σcompute/Σaudio (the TRUE real-time factor: duration-weighted, so it's immune
    to frame-vs-step size — no 2× inflation — and buffering calls with ~0 compute average in instead of
    reading as rtf≈0). `rtf_p95`/`rtf_max` = p95/max of per-1 s-bucket RTFs (the worst second in the
    window, a meaningful tail — not the worst single frame)."""
    total_c = sum(c for _t, c, _a in entries)
    total_a = sum(a for _t, _c, a in entries)
    if total_a <= 0:
        return []
    rtf = total_c / total_a
    buckets: dict[int, list[float]] = {}
    for t, c, a in entries:
        cur = buckets.setdefault(int(t), [0.0, 0.0])
        cur[0] += c; cur[1] += a
    bucket_rtfs = [c / a for c, a in buckets.values() if a > 0]
    return [
        {"kind": "sample", "source": "diart", "metric": "rtf", "value": rtf},
        {"kind": "sample", "source": "diart", "metric": "rtf_p95", "value": _pctl(bucket_rtfs, 95)},
        {"kind": "sample", "source": "diart", "metric": "rtf_max",
         "value": max(bucket_rtfs) if bucket_rtfs else rtf},
    ]


def _cgroup_cpu_pct(prev: tuple[int, float], cur: tuple[int, float], ncpus: int) -> float:
    """CPU% of TOTAL capacity (all cores, like psutil) from two cgroup-v2 `cpu.stat` samples.
    prev/cur = (usage_usec cumulative, wall_monotonic_sec). Δcpu-time ÷ (Δwall × ncpus). Pure →
    unit-testable. Degenerate (Δwall<=0, ncpus<=0) → 0; clamped 0–100."""
    d_usage = cur[0] - prev[0]                     # microseconds of CPU time consumed
    d_wall = (cur[1] - prev[1]) * 1_000_000.0      # microseconds of wall time elapsed
    if d_wall <= 0 or ncpus <= 0:
        return 0.0
    return max(0.0, min(100.0, (d_usage / (d_wall * ncpus)) * 100.0))


def _read_cgroup() -> "tuple[int, int] | None":
    """(cpu.usage_usec, memory.current bytes) from cgroup v2. None off cgroup-v2 (dev/macOS) → sampler no-ops."""
    try:
        with open("/sys/fs/cgroup/cpu.stat") as fh:
            usage = next(int(line.split()[1]) for line in fh if line.startswith("usage_usec"))
        with open("/sys/fs/cgroup/memory.current") as fh:
            mem = int(fh.read().strip())
        return usage, mem
    except (OSError, StopIteration, ValueError, IndexError):
        return None


def _container_samples(source: str = "cvm:capture-diart") -> list[dict]:
    """This CONTAINER's own cgroup CPU% + RAM — isolates diart from the whole-CVM psutil number
    (`cvm:conclave.*`) so per-service resource use is visible (scaling analysis). Guarded: no-op off
    cgroup-v2. First call emits only ram_mb (CPU% needs a prior sample for the delta)."""
    global _cgroup_prev
    cur = _read_cgroup()
    if cur is None:
        return []
    usage, mem = cur
    wall = time.monotonic()
    out = [{"kind": "sample", "source": source, "metric": "ram_mb", "value": mem / 1_048_576.0}]
    if _cgroup_prev is not None:
        cpu = _cgroup_cpu_pct(_cgroup_prev, (usage, wall), os.cpu_count() or 1)
        out.append({"kind": "sample", "source": source, "metric": "cpu_pct", "value": cpu})
    _cgroup_prev = (usage, wall)
    return out


def _drain_window() -> list[dict]:
    """Snapshot the aggregation window. lag/asr/counters reset per-flush (responsive); rtf is a ROLLING
    RTF_WINDOW_SEC window (pruned by age, NOT cleared) so it stays smooth. Returns wire-shaped messages."""
    with _lock:
        _now = time.monotonic()
        _rtf[:] = [e for e in _rtf if _now - e[0] <= RTF_WINDOW_SEC]   # prune old; keep the rolling window
        rtf_entries = list(_rtf)
        lag, asr = _lag[:], _asr_ms[:]
        counters = dict(_counters)
        discrete = _discrete[:]
        _lag.clear(); _asr_ms.clear()
        _counters.clear(); _discrete.clear()

    msgs: list[dict] = list(discrete)
    msgs.extend(_rtf_samples(rtf_entries))
    if lag:
        msgs.append({"kind": "sample", "source": "diart", "metric": "lag_sec", "value": max(lag)})
        msgs.append({"kind": "sample", "source": "diart", "metric": "lag_mean_sec",
                     "value": statistics.fmean(lag)})
    if asr:
        msgs.append({"kind": "sample", "source": "asr", "metric": "latency_ms", "value": _pctl(asr, 50)})
        msgs.append({"kind": "sample", "source": "asr", "metric": "latency_p95_ms", "value": _pctl(asr, 95)})
    for name, n in counters.items():
        msgs.append({"kind": "sample", "source": "diart", "metric": name, "value": float(n)})
    # Per-container resource use (this diart container's own cgroup) — isolates diart from the whole-CVM
    # psutil number so scaling analysis can see "how much is diart vs conclave/infra". No-op off cgroup-v2.
    msgs.extend(_container_samples())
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
