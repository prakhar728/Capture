"""ASR client — transcribe a (diarized, single-speaker) audio span via NEAR Whisper.

This is P3 of the migration: the transcription orchestration Conclave's `record_routes._transcribe`
did for in-person meetings moves INTO capture. capture already offloads ASR to NEAR Whisper for online
meetings (the recato-bot's transcription-client); this mirrors it for the in-person single-mic path.

The in-person orchestrator hands each finalized diarization span's audio here; we POST it to the
OpenAI-compatible transcription endpoint (the same one Conclave used) and return the text. Because the
span is already one speaker's clean audio, one span → one `{start, end, text}` segment, attributed to
that span's `local_speaker` upstream.

Transport is injectable (`Transcriber`) so the orchestrator is unit-testable without a live ASR.
"""
from __future__ import annotations

import io
import wave
from typing import Protocol

import numpy as np

from diarization import config


class Transcriber(Protocol):
    """Anything that turns a diarized span into text. Faked in tests.

    `needs_audio`: True (NEAR) → the orchestrator slices the span's audio and passes it; False
    (Deepgram) → text comes from the shared live session by time-range, so the slice is skipped.
    `span` (optional) lets a session-backed transcriber look up its own buffer; audio-based
    transcribers ignore it.
    """

    needs_audio: bool

    def transcribe(self, audio: np.ndarray, sample_rate: int, span=None) -> str: ...


def _wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm16.tobytes())
    return buf.getvalue()


class NearWhisperTranscriber:
    """POSTs a span to an OpenAI-compatible /v1/audio/transcriptions endpoint (NEAR Whisper).

    Mirrors Conclave's `_transcribe`: multipart file + model + response_format=verbose_json, optional
    bearer token. Joins the returned segments into one string for the span (one speaker, so the text is
    contiguous). Network/transport only — no diarization, no identity.
    """

    needs_audio = True   # NEAR transcribes the sliced span audio (vs Deepgram's session buffer)

    def __init__(self, url: str | None = None, token: str | None = None, model: str | None = None,
                 timeout: float = 120.0, language: str | None = None):
        self._url = (url or config.TRANSCRIPTION_SERVICE_URL).rstrip("/")
        self._token = token if token is not None else config.TRANSCRIPTION_SERVICE_TOKEN
        self._model = model or config.TRANSCRIPTION_MODEL
        # #36: force the decode language (default "en"); "" → auto-detect (the pre-#36 behavior).
        self._language = language if language is not None else config.TRANSCRIPTION_LANGUAGE
        self._timeout = timeout

    def transcribe(self, audio: np.ndarray, sample_rate: int, span=None) -> str:
        import time

        import httpx

        # `span` is ignored: NEAR transcribes the audio it is handed (the orchestrator sliced it).
        if not self._url:
            raise RuntimeError("CAPTURE_TRANSCRIPTION_SERVICE_URL unset — ASR not configured")
        # The configured URL may be the base (…/near.ai) or already the full endpoint
        # (…/v1/audio/transcriptions). Don't double the path.
        base = self._url.rstrip("/")
        endpoint = base if base.endswith("/v1/audio/transcriptions") else f"{base}/v1/audio/transcriptions"
        headers = {"Authorization": f"Bearer {self._token}"} if self._token else {}
        wav = _wav_bytes(audio, sample_rate)
        # #36: force English (or the configured language) + temperature=0 for deterministic decoding.
        # near.ai honors both; pinning the language stops per-span auto-detect from mis-detecting +
        # garbling short/accented English. Empty language → omit the field (restores auto-detect).
        data: dict[str, str] = {"model": self._model, "response_format": "verbose_json", "temperature": "0"}
        if self._language:
            data["language"] = self._language
        # Retry transient transport errors (TLS EOF / connect resets) — a single flaky ASR
        # call must not bubble up and tear down the live capture WS. Each attempt uses a
        # fresh client/connection.
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                with httpx.Client(timeout=self._timeout) as client:
                    resp = client.post(
                        endpoint,
                        headers=headers,
                        files={"file": ("span.wav", wav, "audio/wav")},
                        data=data,
                    )
                    resp.raise_for_status()
                    payload = resp.json()
                return _text_from_payload(payload)
            except httpx.TransportError as exc:  # ConnectError/ReadError/RemoteProtocolError — transient
                last_exc = exc
                time.sleep(0.4 * (attempt + 1))
        raise last_exc  # exhausted retries — caller (inperson._transcribe_span) skips the span


def _text_from_payload(payload: dict) -> str:
    """Pull text out of an OpenAI verbose_json response (segments[].text or top-level text)."""
    segs = payload.get("segments")
    if isinstance(segs, list) and segs:
        return " ".join(str(s.get("text", "")).strip() for s in segs).strip()
    return str(payload.get("text", "")).strip()


def build_transcriber(diarizer=None) -> Transcriber:
    """Select the live transcriber by `config.TRANSCRIBER_ENGINE` (near | deepgram).

    `deepgram` shares the live diarizer's Deepgram session (text comes from the SAME stream as
    diarization — no second ASR), so it REQUIRES the live engine to be a `DeepgramLiveDiarizer`.
    `near` (default) is the standalone NEAR Whisper client, unchanged, and ignores `diarizer`.
    """
    engine = config.TRANSCRIBER_ENGINE
    if engine == "deepgram":
        from diarization.deepgram_engine import DeepgramLiveDiarizer, DeepgramTranscriber

        if not isinstance(diarizer, DeepgramLiveDiarizer):
            raise RuntimeError(
                "CAPTURE_TRANSCRIBER=deepgram requires CAPTURE_DIARIZER=deepgram "
                "(the transcriber shares the live engine's Deepgram session)"
            )
        return DeepgramTranscriber(diarizer.session)
    return NearWhisperTranscriber()
