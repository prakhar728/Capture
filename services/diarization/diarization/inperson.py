"""In-person session orchestrator (P2 + P3) — single mixed mic → speaker-attributed transcript.

One person opens one mic and records the room; this drives that single mixed stream through:
    diart live diarization  →  per finalized span: slice audio → NEAR Whisper ASR → text
    →  publish {start,end,text, speaker:<local_speaker>} to Redis `transcription_segments`
so Conclave's existing online consumer ingests in-person segments unchanged (see INPERSON-DESIGN.md).

It mirrors the online recato-bot's model (per-speaker audio → ASR → speaker-attributed segment), except
the speaker split is ACOUSTIC (the diarizer) instead of structural (platform DOM streams). Identity
(local_speaker → real person) is resolved post-meeting by VFTE, not here — capture never identifies.

Transport-agnostic on purpose: `feed()/finish()` take raw float frames and the diarizer / ASR / publisher
are injected, so the WS endpoint is a thin shell and the whole orchestration is unit-testable with fakes.
The full recording is buffered so it can be handed to the authoritative DiariZen post-pass + uploaded to
Conclave at meeting-end.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Iterable

import numpy as np

log = logging.getLogger("capture-diarization.inperson")

from diarization import config
from diarization import metrics
from diarization.asr import Transcriber
from diarization.base import Segment
from diarization.publisher import Publisher

# A diarized span shorter than this isn't worth an ASR round-trip (CAM++/Whisper need ~1s anyway).
_MIN_ASR_SEC = 0.4


class InPersonSession:
    """Drives one in-person meeting: diarize → per-span ASR → publish; buffers the recording."""

    def __init__(self, *, diarizer, asr: Transcriber, publisher: Publisher, uid: str, workspace: str,
                 sample_rate: int | None = None, clock=None):
        self._diarizer = diarizer
        self._asr = asr
        self._publisher = publisher
        self._uid = uid
        self._workspace = workspace
        self._sr = sample_rate or config.TARGET_SAMPLE_RATE
        self._clock = clock                      # optional () -> ISO8601 for absolute_* stamps
        self._recording: list[np.ndarray] = []
        self._n = 0
        self._started = False

    # ── lifecycle ───────────────────────────────────────────────

    def start(self) -> None:
        self._diarizer.start(self._workspace)
        self._recording = []
        self._n = 0
        self._started = True

    def feed(self, chunk: np.ndarray) -> list[dict]:
        """Push one audio frame; return (and publish) any segments finalized by it.

        Synchronous: the WS shell runs this in a threadpool (the ASR call blocks), so diarize → ASR →
        publish happens off the event loop and the publisher's redis client lives on one thread.

        NOTE: this is the COUPLED path (ingest→diarize→ASR in one call). The live WS endpoint no longer
        uses it — it drives `feed_audio()` + `transcribe_and_publish()` on SEPARATE tasks so a slow ASR
        can never stall the socket reader (see service.py). `feed()` is retained for the unit tests and
        any batch/offline caller where blocking is fine.
        """
        if not self._started:
            raise RuntimeError("feed() before start()")
        return self._handle_spans(self._feed_diarize(chunk))

    def _feed_diarize(self, chunk: np.ndarray) -> list[Segment]:
        """Ingest one frame — buffer it (lossless) + diarize (streaming, fast) — WITHOUT ASR."""
        block = np.asarray(chunk, dtype=np.float32).ravel()
        self._recording.append(block)
        self._n += block.size
        return list(self._diarizer.feed(block, self._sr))

    # ── decoupled API (the live WS path) ────────────────────────
    # The reader task calls feed_audio() (fast: buffer + diarize) and never blocks on ASR; a separate
    # task calls transcribe_and_publish() on the returned spans (slow: ASR). Audio + diarization stay
    # lossless/in-order; the live transcript is best-effort (DiariZen re-transcribes the full audio).

    def feed_audio(self, chunk: np.ndarray) -> list[Segment]:
        """Reader path: buffer the frame + diarize it; return finalized spans (NO ASR)."""
        if not self._started:
            raise RuntimeError("feed_audio() before start()")
        return self._feed_diarize(chunk)

    # ── diarize-decoupled API (#29b) ────────────────────────────
    # feed_audio() bundles buffer+diarize, so at RTF>1 the reader that calls it stalls the socket.
    # Split it: the WS reader calls append_recording() (instant, always-realtime → socket never clogs),
    # a SEPARATE diarize consumer calls diarize_only(). The recording buffer is thus filled by the reader,
    # so a slow/cancelled diarize consumer can never lose recording audio (DiariZen re-diarizes it anyway).

    def append_recording(self, chunk: np.ndarray) -> None:
        """Reader path: buffer one frame into the recording (lossless) — NO diarize, NO ASR. O(1)."""
        block = np.asarray(chunk, dtype=np.float32).ravel()
        self._recording.append(block)
        self._n += block.size

    def diarize_only(self, chunk: np.ndarray) -> list[Segment]:
        """Diarize-consumer path: diarize one frame (streaming) → finalized spans. Does NOT buffer the
        recording (append_recording already did) — decouples diarize wall-time from the socket reader."""
        if not self._started:
            raise RuntimeError("diarize_only() before start()")
        block = np.asarray(chunk, dtype=np.float32).ravel()
        return list(self._diarizer.feed(block, self._sr))

    def finish_diarize(self) -> list[Segment]:
        """Flush the diarizer's trailing spans (NO ASR). Marks the session ended."""
        if not self._started:
            return []
        self._started = False
        return list(self._diarizer.finish())

    def transcribe_and_publish(self, span: Segment) -> dict | None:
        """Processor path: ASR one diarized span → shape + publish the segment (the SLOW half).
        Returns the segment, or None if the span is too short / empty / ASR failed."""
        seg = self._transcribe_span(span)
        if seg is None:
            return None
        self._publisher.publish_transcription(self._uid, [seg])
        return seg

    def finish(self) -> list[dict]:
        """Flush the diarizer's trailing spans (transcribe + publish them too) — COUPLED path (tests)."""
        if not self._started:
            return []
        self._started = False
        return self._handle_spans(self._diarizer.finish())

    def recording(self) -> np.ndarray:
        """The full mono recording so far (for the post-pass handoff + Conclave upload)."""
        return np.concatenate(self._recording) if self._recording else np.zeros(0, np.float32)

    # ── per-span ASR + publish ──────────────────────────────────

    def _handle_spans(self, spans: Iterable[Segment]) -> list[dict]:
        out: list[dict] = []
        for span in spans:
            seg = self._transcribe_span(span)
            if seg is None:
                continue
            self._publisher.publish_transcription(self._uid, [seg])
            out.append(seg)
        return out

    def _transcribe_span(self, span: Segment) -> dict | None:
        """Slice the span's audio, ASR it, and shape one speaker-attributed segment (or None)."""
        if span.duration < _MIN_ASR_SEC:
            return None
        audio = self._slice(span.start, span.end)
        if audio.size == 0:
            return None
        try:
            _t0 = time.monotonic()
            text = self._asr.transcribe(audio, self._sr).strip()
            metrics.note_asr_latency((time.monotonic() - _t0) * 1000.0)
        except Exception as exc:  # noqa: BLE001 — a failed ASR span must NOT tear down the live session
            metrics.incr("asr_failures")
            log.warning("inperson: ASR failed for span %.2f-%.2f (%s) — skipping span",
                        span.start, span.end, exc)
            return None
        if not text:
            return None
        seg = {
            "start": round(span.start, 3),
            "end": round(span.end, 3),
            "text": text,
            "speaker": span.local_speaker,   # ← local_speaker, NOT identity; VFTE names it later
            "completed": True,
        }
        if self._clock is not None:
            seg["absolute_start_time"] = self._clock(span.start)
            seg["absolute_end_time"] = self._clock(span.end)
        return seg

    def _slice(self, start_sec: float, end_sec: float) -> np.ndarray:
        a = max(0, int(start_sec * self._sr))
        b = min(self._n, int(end_sec * self._sr))
        if b <= a:
            return np.zeros(0, np.float32)
        full = self.recording()
        return full[a:b]
