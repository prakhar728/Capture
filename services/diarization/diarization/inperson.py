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
import os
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
                 sample_rate: int | None = None, clock=None, recording_dir: str | None = None):
        self._diarizer = diarizer
        self._asr = asr
        self._publisher = publisher
        self._uid = uid
        self._workspace = workspace
        self._sr = sample_rate or config.TARGET_SAMPLE_RATE
        self._clock = clock                      # optional () -> ISO8601 for absolute_* stamps
        # Recording is streamed to an EPHEMERAL int16-PCM file on encrypted disk (not held in RAM).
        self._rec_dir = recording_dir or config.RECORDING_DIR
        self._rec_path = os.path.join(self._rec_dir, f"{uid}.pcm")
        self._rec_fh = None                      # write handle, opened at start()
        self._n = 0                              # samples written (for _slice bounds)
        self._started = False

    # ── lifecycle ───────────────────────────────────────────────

    def start(self) -> None:
        self._diarizer.start(self._workspace)
        os.makedirs(self._rec_dir, exist_ok=True)
        self._rec_fh = open(self._rec_path, "wb")   # fresh recording (truncate any stale file for this uid)
        self._n = 0
        self._started = True

    # ── disk-backed recording buffer (int16 PCM on encrypted disk) ──

    def _write_block(self, block: np.ndarray) -> None:
        """Append one float32 frame to the on-disk recording as int16 PCM (buffered write, O(1) — NO
        per-frame fsync, so the reader fast-path never blocks on disk). Round-trips losslessly for
        int16-derived audio (the real WS input); arbitrary floats quantize to int16."""
        if self._rec_fh is None:
            return
        pcm = np.clip(np.round(block * 32768.0), -32768, 32767).astype("<i2")
        self._rec_fh.write(pcm.tobytes())
        self._n += block.size

    def _read_pcm(self, byte_off: int, byte_len: int | None) -> np.ndarray:
        """Read a byte range of the recording back as float32 (flushing pending writes first). Used by
        recording() (whole file) and _slice() (one span's range). Missing/empty → zeros."""
        if self._rec_fh is not None:
            self._rec_fh.flush()
        try:
            with open(self._rec_path, "rb") as fh:
                if byte_off:
                    fh.seek(byte_off)
                raw = fh.read() if byte_len is None else fh.read(byte_len)
        except OSError:
            return np.zeros(0, np.float32)
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0

    def close_recording(self) -> None:
        """Close the write handle (keeps the file — for a final read/upload)."""
        if self._rec_fh is not None:
            try:
                self._rec_fh.close()
            finally:
                self._rec_fh = None

    def cleanup_recording(self) -> None:
        """Close + DELETE the ephemeral recording file (call after the post-pass handoff, regardless of the
        user's save choice — the persistent consented copy is the separate #30 path)."""
        self.close_recording()
        try:
            os.remove(self._rec_path)
        except OSError:
            pass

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
        self._write_block(block)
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
        """Reader path: buffer one frame into the on-disk recording (lossless int16 PCM) — NO diarize,
        NO ASR. O(1) buffered write."""
        block = np.asarray(chunk, dtype=np.float32).ravel()
        self._write_block(block)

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
        """The full mono recording so far (for the post-pass handoff + Conclave upload), read from the
        on-disk int16 PCM file as float32."""
        return self._read_pcm(0, None)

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
        """ASR one diarized span → one speaker-attributed segment (or None).

        Audio-based transcribers (NEAR) get the sliced span audio; session-backed ones (Deepgram,
        `needs_audio=False`) read text by time-range from the shared live stream, so the slice is
        skipped. `span` is passed either way so the session-backed path can look up its own buffer.
        """
        if span.duration < _MIN_ASR_SEC:
            return None
        if getattr(self._asr, "needs_audio", True):
            audio = self._slice(span.start, span.end)
            if audio.size == 0:
                return None
        else:
            audio = np.zeros(0, np.float32)
        try:
            _t0 = time.monotonic()
            text = self._asr.transcribe(audio, self._sr, span=span).strip()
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
        """Read just this span's audio from disk (seek + read the int16 byte range) — O(span), not the
        old O(meeting) full-recording concatenate-per-span."""
        a = max(0, int(start_sec * self._sr))
        b = min(self._n, int(end_sec * self._sr))
        if b <= a:
            return np.zeros(0, np.float32)
        return self._read_pcm(a * 2, (b - a) * 2)   # int16 = 2 bytes/sample
