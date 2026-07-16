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

# rtf_p95/rtf_max need a real tail population: p95 over the 10 s rtf window was
# ≤10 one-second buckets (i.e. "the worst second of the last ten" — not a p95).
# The tail window keeps ~60 buckets while `rtf` itself stays the smooth 10 s read.
TAIL_WINDOW_SEC = float(os.environ.get("CAPTURE_RTF_TAIL_WINDOW_SEC", "60"))

_lock = Lock()
# All live-pipeline accumulators are keyed by SESSION (the meeting uid): one diart
# process serves every concurrent WS session, and pooling them made rtf/lag
# meaningless the moment two people recorded at once. "" = unattributed/global
# (bench tools, callers that predate sessions) — emitted without a session dim.
_rtf: dict[str, list[tuple[float, float, float]]] = {}   # sid -> (t_monotonic, compute_sec, audio_sec)
_lat: dict[str, list[float]] = {}    # sid -> per-chunk arrival→diarized latency (sec)
_buf: dict[str, list[float]] = {}    # sid -> buffered-audio backlog snapshots (sec)
_session_ws: dict[str, str] = {}     # sid -> workspace (stamped as workspace_id on the wire)
_ended: set[str] = set()             # sids to drop AFTER their final drain
_cgroup_prev: "tuple[int, float] | None" = None   # (cpu.usage_usec, wall_monotonic) — for per-container CPU%
_asr_ms: list[float] = []
_counters: dict[str, int] = {}
_discrete: list[dict] = []  # one-off samples/events already in wire shape
_gauges: dict[tuple[str, str], "object"] = {}  # (source, metric) -> zero-arg callable, read every flush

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


# ── session lifecycle (per-session attribution) ──────────────────────────────

def session_started(session: str, workspace: str | None = None) -> None:
    """Register a live session so its samples carry dims.session (+ workspace_id)."""
    if not enabled():
        return
    try:
        with _lock:
            _ended.discard(session)
            if workspace:
                _session_ws[session] = workspace
    except Exception:  # noqa: BLE001
        pass


def session_ended(session: str) -> None:
    """Mark a session done. Its accumulators survive until the NEXT flush (so the
    final seconds still emit) and are dropped after — no unbounded growth."""
    if not enabled():
        return
    try:
        with _lock:
            _ended.add(session)
    except Exception:  # noqa: BLE001
        pass


def register_gauge(source: str, metric: str, fn) -> None:
    """Register a zero-arg callable sampled at every flush (e.g. live session count).
    Emitting continuously (not on change) is what lets the dashboard tell '0 sessions'
    apart from 'diart is down' by sample age."""
    _gauges[(source, metric)] = fn


# ── hot-path note functions (O(1), never raise) ──────────────────────────────

def note_rtf(compute_sec: float, audio_sec: float, session: str = "") -> None:
    """Record one diarize call's wall-time + the audio it consumed. RTF is computed DURATION-WEIGHTED at
    flush (Σcompute/Σaudio over the rolling window), NOT per-call — so it's immune to the WS-frame-vs-step
    size mismatch (no 2× inflation) and to buffering calls (which add ~0 compute AND their audio, so they
    average in correctly instead of showing up as spurious rtf≈0). Keyed by session."""
    if not enabled():
        return
    try:
        with _lock:
            _rtf.setdefault(session, []).append((time.monotonic(), float(compute_sec), float(audio_sec)))
    except Exception:  # noqa: BLE001
        pass


def note_chunk_latency(seconds: float, session: str = "") -> None:
    """One chunk's TRUE lag: WS-arrival → diarize-complete (queue wait + in-flight
    compute). Emitted as lag_sec (max) / lag_mean_sec per flush. The old lag —
    qsize×chunk_sec, queued-audio only, reset to 0 on every reconnect — undercounted;
    that backlog proxy still exists as `buffered_audio_sec` via note_buffered."""
    if not enabled():
        return
    try:
        with _lock:
            _lat.setdefault(session, []).append(float(seconds))
    except Exception:  # noqa: BLE001
        pass


def note_buffered(seconds: float, session: str = "") -> None:
    """Seconds of audio sitting in the queue awaiting diarize (the backlog proxy)."""
    if not enabled():
        return
    try:
        with _lock:
            _buf.setdefault(session, []).append(float(seconds))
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


def event(event_type: str, meta: dict | None = None, *, workspace_id: str | None = None,
          origin: str | None = None, value_num: float | None = None) -> None:
    """A product event (recording_started/stopped, …) → analytics_events downstream.
    workspace_id/origin/value_num map straight onto the analytics_events columns
    (the Conclave metrics_consumer already forwards them)."""
    if not enabled():
        return
    try:
        msg: dict = {"kind": "event", "event_type": event_type, "meta": meta}
        if workspace_id:
            msg["workspace_id"] = workspace_id
        if origin:
            msg["origin"] = origin
        if value_num is not None:
            msg["value_num"] = float(value_num)
        with _lock:
            _discrete.append(msg)
    except Exception:  # noqa: BLE001
        pass


# ── periodic flush (off the hot path) ────────────────────────────────────────

def _pctl(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    k = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return s[k]


def _rtf_samples(entries: list[tuple[float, float, float]], *, now: float | None = None) -> list[dict]:
    """Wire-shaped RTF samples from rolling `(t_monotonic, compute_sec, audio_sec)` entries. PURE →
    unit-testable. `rtf` = Σcompute/Σaudio over the last RTF_WINDOW_SEC (the TRUE real-time factor:
    duration-weighted, so it's immune to frame-vs-step size — no 2× inflation — and buffering calls
    with ~0 compute average in instead of reading as rtf≈0). `rtf_p95`/`rtf_max` = p95/max of
    per-1 s-bucket RTFs over ALL entries handed in (the TAIL_WINDOW_SEC population — a p95 over ~10
    buckets was just "the worst recent second"). `now` anchors the rtf window; defaults to the newest
    entry so pure-input tests stay deterministic."""
    if not entries:
        return []
    anchor = max(t for t, _c, _a in entries) if now is None else now
    recent = [e for e in entries if anchor - e[0] <= RTF_WINDOW_SEC]
    total_c = sum(c for _t, c, _a in recent)
    total_a = sum(a for _t, _c, a in recent)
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
    """Snapshot the aggregation window. lat/buf/asr/counters reset per-flush (responsive); rtf is a
    ROLLING window per session (pruned to TAIL_WINDOW_SEC, NOT cleared) so `rtf` stays smooth and
    p95/max keep a real tail population. Per-session accumulators emit one sample-set per live
    session (dims.session + workspace_id); ended sessions drain once more, then their state drops.
    Returns wire-shaped messages."""
    with _lock:
        _now = time.monotonic()
        for sid in list(_rtf):
            _rtf[sid] = [e for e in _rtf[sid] if _now - e[0] <= TAIL_WINDOW_SEC]
        rtf_by_sid = {sid: list(es) for sid, es in _rtf.items() if es}
        lat_by_sid = {sid: xs[:] for sid, xs in _lat.items() if xs}
        buf_by_sid = {sid: xs[:] for sid, xs in _buf.items() if xs}
        ws_snapshot = dict(_session_ws)
        for xs in _lat.values():
            xs.clear()
        for xs in _buf.values():
            xs.clear()
        asr = _asr_ms[:]
        counters = dict(_counters)
        discrete = _discrete[:]
        _asr_ms.clear()
        _counters.clear(); _discrete.clear()
        # ended sessions: this drain still carries their final samples (snapshotted
        # above); drop the state now so nothing accumulates for dead sessions.
        for sid in _ended:
            _rtf.pop(sid, None); _lat.pop(sid, None); _buf.pop(sid, None); _session_ws.pop(sid, None)
        _ended.clear()

    def stamp(ms: list[dict], sid: str) -> list[dict]:
        ws = ws_snapshot.get(sid)
        for m in ms:
            if sid:
                m["dims"] = {**(m.get("dims") or {}), "session": sid}
            if ws:
                m["workspace_id"] = ws
        return ms

    msgs: list[dict] = list(discrete)
    for sid, entries in sorted(rtf_by_sid.items()):
        msgs.extend(stamp(_rtf_samples(entries, now=_now), sid))
    for sid, lat in sorted(lat_by_sid.items()):
        msgs.extend(stamp([
            {"kind": "sample", "source": "diart", "metric": "lag_sec", "value": max(lat)},
            {"kind": "sample", "source": "diart", "metric": "lag_mean_sec", "value": statistics.fmean(lat)},
        ], sid))
    for sid, buf in sorted(buf_by_sid.items()):
        msgs.extend(stamp([
            {"kind": "sample", "source": "diart", "metric": "buffered_audio_sec", "value": max(buf)},
        ], sid))
    if asr:
        msgs.append({"kind": "sample", "source": "asr", "metric": "latency_ms", "value": _pctl(asr, 50)})
        msgs.append({"kind": "sample", "source": "asr", "metric": "latency_p95_ms", "value": _pctl(asr, 95)})
    for name, n in counters.items():
        msgs.append({"kind": "sample", "source": "diart", "metric": name, "value": float(n)})
    # Registered gauges (e.g. diart.active_sessions) — read every flush so the series is a
    # continuous beat: the dashboard can tell "0 sessions" apart from "diart down" by age.
    for (source, metric), fn in list(_gauges.items()):
        try:
            msgs.append({"kind": "sample", "source": source, "metric": metric, "value": float(fn())})
        except Exception:  # noqa: BLE001 — a broken gauge must not kill the flush
            pass
    # Per-container resource use (this diart container's own cgroup) — isolates diart from the whole-CVM
    # psutil number so scaling analysis can see "how much is diart vs conclave/infra". No-op off cgroup-v2.
    msgs.extend(_container_samples())
    # Track 0: MERGE the per-policy/run context into every sample's dims (a sample's own keys — e.g.
    # session — win on collision) so a sweep cell's curve stays attributable alongside session dims.
    if _ctx:
        for m in msgs:
            if m.get("kind") == "sample":
                m["dims"] = {**_ctx, **(m.get("dims") or {})}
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
