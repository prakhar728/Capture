"""Build the configured streaming diarizer (lazy import keeps the caller torch-free).

Ported from the donor's `main._default_diarizer_factory`. diart and diarizen pin incompatible torch
versions, so each lives in its own venv and its import stays lazy here — only the selected engine's
stack loads. A missing engine venv surfaces as a clean `DiarizerUnavailable`, not a 500.
"""
from __future__ import annotations

from diarization import config


class DiarizerUnavailable(RuntimeError):
    """The configured engine is unknown or its venv/deps are not installed."""


def build_diarizer():
    """Construct the engine named by `config.DIARIZATION_ENGINE` (diart | diarizen | remote)."""
    engine = config.DIARIZATION_ENGINE
    try:
        if engine == "diart":
            from diarization.diart_engine import DiartDiarizer

            return DiartDiarizer(
                offline=True,
                step=config.DIART_STEP, latency=config.DIART_LATENCY,
                segmentation=config.DIART_SEGMENTATION, embedding=config.DIART_EMBEDDING,
            )
        if engine == "diarizen":
            from diarization.diarizen_engine import DiariZenDiarizer

            return DiariZenDiarizer()
        if engine == "remote":
            from diarization.remote_engine import RemoteDiariZenDiarizer

            if not config.DIARIZER_REMOTE_URL:
                raise DiarizerUnavailable("remote diarizer selected but CAPTURE_DIARIZER_URL unset")
            return RemoteDiariZenDiarizer()
    except ImportError as exc:
        raise DiarizerUnavailable(f"diarizer engine '{engine}' not installed: {exc}") from exc
    raise DiarizerUnavailable(f"diarizer engine '{engine}' not available")
