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
import wave

import httpx
import numpy as np

from diarization import config
from .base import Segment, StreamingDiarizer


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
    segs = [
        Segment(
            float(u["start"]),
            float(u["end"]),
            f"g{int(u.get('speaker', 0))}",
            text=(u.get("transcript") or "").strip(),
        )
        for u in utterances
    ]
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
