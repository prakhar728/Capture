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
from collections.abc import Iterable

import numpy as np

log = logging.getLogger("capture-diarization.inperson")

from diarization import config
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
        """
        if not self._started:
            raise RuntimeError("feed() before start()")
        block = np.asarray(chunk, dtype=np.float32).ravel()
        self._recording.append(block)
        self._n += block.size
        return self._handle_spans(self._diarizer.feed(block, self._sr))

    def finish(self) -> list[dict]:
        """Flush the diarizer's trailing spans (transcribe + publish them too)."""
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
            text = self._asr.transcribe(audio, self._sr).strip()
        except Exception as exc:  # noqa: BLE001 — a failed ASR span must NOT tear down the live session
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
