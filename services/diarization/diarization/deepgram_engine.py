"""Deepgram engines — managed cloud diarization + ASR, torch-free (no venv).

Two engines behind the same `StreamingDiarizer` seam, selected by mode in `factory.build_diarizer`:

  * `DeepgramBatchDiarizer` (mode="batch", the worker/post-pass) — buffers the clip and POSTs it to
    Deepgram's pre-recorded `/v1/listen?diarize&utterances`, mapping each utterance to a
    `Segment(start, end, "g{N}", text=<transcript>)`. It is the ONLY engine that fills `Segment.text`
    (it transcribes in the same call), which is what lets Conclave's reconcile REPLACE the transcript
    (single-source) instead of overlap-relabelling. Shaped exactly like `remote_engine.py`
    (`buffered_batch=True`, all work in `finish()`).

  * `DeepgramLiveDiarizer` + `DeepgramSession` + `DeepgramTranscriber` (mode="live") — the streaming
    twin-faced session. Added in M2 (below).

Deepgram returns anonymous speaker ints only — never embeddings. VFTE voiceprints are unaffected: FPM
re-embeds each span downstream exactly as with diart/DiariZen (see IMPLEMENTATION.md §5). `mip_opt_out`
is always sent so Deepgram retains nothing beyond processing the request.
"""
from __future__ import annotations

import io
import json
import logging
import threading
import wave
from urllib.parse import urlencode

import httpx
import numpy as np

from diarization import config
from .base import Segment, StreamingDiarizer

log = logging.getLogger("capture-diarization.deepgram")


def _to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    """Mono 16-bit PCM WAV — the container Deepgram batch auto-detects (same helper as remote_engine)."""
    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm16.tobytes())
    return buf.getvalue()


def utterances_to_segments(utterances: list[dict]) -> list[Segment]:
    """Map Deepgram batch `results.utterances[]` → text-carrying Segments with g{N} labels.

    Speaker int → `g{N}` matches DiariZen's linker convention, so downstream (identify-spans,
    reconcile, the FE speaker-colour map) treats Deepgram and DiariZen labels identically.
    """
    segs: list[Segment] = []
    for u in utterances:
        try:
            start, end = float(u["start"]), float(u["end"])
            spk = int(u.get("speaker") or 0)
        except (KeyError, TypeError, ValueError):
            # Skip ONE malformed utterance rather than raising and losing the whole authoritative
            # post-pass for the clip (Deepgram shouldn't emit these with diarize=true — defensive).
            log.warning("deepgram batch: skipping malformed utterance %r", u)
            continue
        segs.append(Segment(start, end, f"g{spk}", text=(u.get("transcript") or "").strip()))
    segs.sort(key=lambda s: (s.start, s.local_speaker))
    return segs


class DeepgramBatchDiarizer(StreamingDiarizer):
    """Buffers session audio, then POSTs it to Deepgram's pre-recorded API in finish()."""

    # Emits ALL segments at finish() — the identify layer must retain the full clip to re-embed each.
    buffered_batch = True

    def __init__(
        self,
        api_key: str | None = None,
        host: str | None = None,
        model: str | None = None,
        sample_rate: int = 16_000,
        timeout: float | None = None,
    ):
        self._api_key = api_key if api_key is not None else config.DEEPGRAM_API_KEY
        self._host = host or config.DEEPGRAM_HOST
        self._model = model or config.DEEPGRAM_MODEL
        self._sample_rate = sample_rate
        self._timeout = timeout if timeout is not None else config.DEEPGRAM_TIMEOUT
        self._buf: list[np.ndarray] = []
        self._started = False
        self._workspace_id = ""

    # ── StreamingDiarizer contract ─────────────────────────────

    def start(self, workspace_id: str) -> None:
        self._workspace_id = workspace_id
        self._buf = []
        self._started = True

    def feed(self, chunk: np.ndarray, sample_rate: int = 16_000) -> list[Segment]:
        if not self._started:
            raise RuntimeError("feed() before start()")
        if sample_rate != self._sample_rate:
            raise ValueError(f"expected {self._sample_rate} Hz, got {sample_rate}")
        self._buf.append(np.asarray(chunk, dtype=np.float32).ravel())
        return []  # batch engine — no incremental output

    def finish(self) -> list[Segment]:
        if not self._started:
            return []
        self._started = False
        if not self._buf:
            return []
        if not self._api_key:
            raise RuntimeError("CAPTURE_DEEPGRAM_API_KEY unset — Deepgram engine not configured")
        audio = np.concatenate(self._buf)
        self._buf = []
        wav = _to_wav_bytes(audio, self._sample_rate)
        params = {
            "model": self._model,
            "diarize": "true",
            "utterances": "true",
            "punctuate": "true",
            "smart_format": "true",
            "mip_opt_out": "true",
        }
        with httpx.Client(timeout=self._timeout) as client:
            resp = client.post(
                f"https://{self._host}/v1/listen",
                params=params,
                headers={"Authorization": f"Token {self._api_key}", "Content-Type": "audio/wav"},
                content=wav,
            )
            resp.raise_for_status()
            payload = resp.json()
        utterances = payload.get("results", {}).get("utterances", []) or []
        return utterances_to_segments(utterances)


# ════════════════════════════════════════════════════════════════════════════════════════════════
# M2 — live streaming (the twin-faced session)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _float_to_pcm16(chunk: np.ndarray) -> bytes:
    """float32 [-1,1] → int16 LE PCM bytes — the linear16 Deepgram expects (no transcode)."""
    return (np.clip(np.asarray(chunk, dtype=np.float32).ravel(), -1.0, 1.0) * 32767).astype("<i2").tobytes()


class SpanBuilder:
    """Group finalized Deepgram words into emit-once-final spans, and answer text-by-time-range.

    This is the deterministic core (ported from the journey harness, thread-free): `add_final` appends
    finalized words; `drain(flush)` emits spans that are safely closed (next word changes speaker, or
    the silence gap exceeds `gap_sec`, or the span exceeds `max_span_sec`); the trailing open group is
    withheld until a later word closes it (or `flush=True`). `text_for` reads the same word buffer by
    time — the transcriber face. Spans are PURE `{start,end,local_speaker}` (text rides text_for), so
    the seam stays identical to diart's.
    """

    def __init__(self, gap_sec: float, max_span_sec: float):
        self.words: list[dict] = []
        self._emitted = 0
        self._gap = gap_sec
        self._max_span = max_span_sec

    def add_final(self, words: list[dict]) -> None:
        for w in words:
            try:
                start, end = float(w["start"]), float(w["end"])
                spk = int(w.get("speaker") or 0)
            except (KeyError, TypeError, ValueError):
                continue   # skip one malformed word rather than ending the whole live preview
            self.words.append({
                "start": start, "end": end, "speaker": spk,
                "word": w.get("punctuated_word") or w.get("word", ""),
            })

    def _boundary(self, i: int) -> bool:
        a, b = self.words[i], self.words[i + 1]
        return b["speaker"] != a["speaker"] or (b["start"] - a["end"]) > self._gap

    def drain(self, flush: bool = False) -> list[Segment]:
        out: list[Segment] = []
        n = len(self.words)
        if n == 0:
            return out
        i = self._emitted
        start_i = i
        while i < n:
            span_len = self.words[i]["end"] - self.words[start_i]["start"]
            at_last = i == n - 1
            cut = (not at_last and self._boundary(i)) or span_len >= self._max_span
            if cut or (at_last and flush):
                grp = self.words[start_i:i + 1]
                out.append(Segment(round(grp[0]["start"], 3), round(grp[-1]["end"], 3),
                                   f"speaker{grp[0]['speaker']}"))   # PURE — text via text_for
                self._emitted = i + 1
                start_i = i + 1
            i += 1
        return out

    def text_for(self, start: float, end: float) -> str:
        return " ".join(w["word"] for w in self.words if w["end"] > start and w["start"] < end).strip()


def _default_connect(url: str, api_key: str):
    """Open Deepgram's live WS (sync client). Split out so tests inject a fake."""
    from websockets.sync.client import connect
    return connect(url, additional_headers={"Authorization": f"Token {api_key}"}, max_size=None)


class DeepgramSession:
    """One Deepgram live WS per meeting, driven behind the SYNC StreamingDiarizer seam.

    A single background receiver thread reads Deepgram `Results`, commits finalized words into a
    `SpanBuilder` (under a lock), and accumulates closed spans. The seam methods are synchronous:
    `feed_audio` sends the PCM chunk and returns any newly-closed spans; `text_for` reads the word
    buffer; `finish` sends CloseStream, waits for the tail, and flushes. On any WS error the live
    preview simply stops — the recording is buffered+uploaded regardless, so the batch post-pass still
    yields the full authoritative transcript (locked decision: live-fail = degrade, never lose data).
    """

    def __init__(self, api_key: str | None = None, host: str | None = None, model: str | None = None,
                 sample_rate: int = 16_000, connect=None):
        self._api_key = api_key if api_key is not None else config.DEEPGRAM_API_KEY
        self._host = host or config.DEEPGRAM_HOST
        self._model = model or config.DEEPGRAM_MODEL
        self._sample_rate = sample_rate
        self._connect = connect or _default_connect
        self._builder = SpanBuilder(config.DEEPGRAM_GAP_SEC, config.DEEPGRAM_MAX_SPAN_SEC)
        self._lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._ready: list[Segment] = []
        self._ws = None
        self._rx: threading.Thread | None = None
        self._closed = threading.Event()
        self._started = False

    def _live_url(self) -> str:
        q = {
            "model": self._model, "encoding": "linear16", "sample_rate": self._sample_rate,
            "channels": 1, "diarize": "true", "interim_results": "true", "punctuate": "true",
            "smart_format": "true", "utterance_end_ms": config.DEEPGRAM_UTTERANCE_END_MS,
            "mip_opt_out": "true",
        }
        return f"wss://{self._host}/v1/listen?" + urlencode(q)

    def start(self, workspace_id: str) -> None:
        if not self._api_key:
            raise RuntimeError("CAPTURE_DEEPGRAM_API_KEY unset — Deepgram engine not configured")
        self._builder = SpanBuilder(config.DEEPGRAM_GAP_SEC, config.DEEPGRAM_MAX_SPAN_SEC)
        self._ready = []
        self._closed.clear()
        self._ws = self._connect(self._live_url(), self._api_key)
        self._rx = threading.Thread(target=self._rx_loop, daemon=True)
        self._rx.start()
        self._started = True

    def _rx_loop(self) -> None:
        try:
            for raw in self._ws:                                 # blocks until a message or close
                try:
                    msg = json.loads(raw)
                except (ValueError, TypeError):
                    continue
                if msg.get("type") != "Results" or not msg.get("is_final"):
                    continue                                     # hold-until-final: commit finals only
                alt = (msg.get("channel", {}).get("alternatives") or [{}])[0]
                words = alt.get("words") or []
                if not words:
                    continue
                with self._lock:
                    self._builder.add_final(words)
                    self._ready.extend(self._builder.drain(flush=False))
        except Exception as exc:  # noqa: BLE001 — a dropped/erroring WS must never crash capture
            log.warning("deepgram live: receiver stopped (%s) — live preview ends; post-pass carries", exc)
        finally:
            self._closed.set()

    def feed_audio(self, chunk: np.ndarray) -> list[Segment]:
        if self._ws is not None and not self._closed.is_set():
            try:
                with self._send_lock:
                    self._ws.send(_float_to_pcm16(chunk))
            except Exception as exc:  # noqa: BLE001 — send failure degrades live only
                log.warning("deepgram live: send failed (%s) — live preview ends", exc)
        with self._lock:
            out, self._ready = self._ready, []
        return out

    def text_for(self, start: float, end: float) -> str:
        with self._lock:
            return self._builder.text_for(start, end)

    def finish(self, drain_timeout: float = 8.0) -> list[Segment]:
        if not self._started:
            return []
        self._started = False
        if self._ws is not None:
            try:
                with self._send_lock:
                    self._ws.send(json.dumps({"type": "CloseStream"}))
            except Exception:  # noqa: BLE001
                pass
            self._closed.wait(timeout=drain_timeout)             # let trailing finals arrive
            try:
                self._ws.close()
            except Exception:  # noqa: BLE001
                pass
        if self._rx is not None:
            self._rx.join(timeout=1.0)
        with self._lock:
            tail = self._builder.drain(flush=True)               # close the last open span
            out = self._ready + tail
            self._ready = []
        return out


class DeepgramLiveDiarizer(StreamingDiarizer):
    """Diarizer face over a `DeepgramSession` — emits pure `{start,end,local_speaker}` (text via the
    transcriber face). `.session` is shared with `DeepgramTranscriber` so both read one WS."""

    def __init__(self, session: DeepgramSession | None = None):
        self.session = session or DeepgramSession()

    def start(self, workspace_id: str) -> None:
        self.session.start(workspace_id)

    def feed(self, chunk: np.ndarray, sample_rate: int = 16_000) -> list[Segment]:
        return self.session.feed_audio(chunk)

    def finish(self) -> list[Segment]:
        return self.session.finish()


class DeepgramTranscriber:
    """Transcriber face — returns text for a span from the SAME session's word buffer (no NEAR call,
    no audio slice). `needs_audio=False` tells the orchestrator to skip slicing the span's audio."""

    needs_audio = False

    def __init__(self, session: DeepgramSession):
        self._session = session

    def transcribe(self, audio: np.ndarray, sample_rate: int, span=None) -> str:
        if span is None:
            return ""
        return self._session.text_for(span.start, span.end)
