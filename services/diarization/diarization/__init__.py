"""capture acoustic-diarization package — transcription-free voice splitting.

Ported from FPM-diarizen-prod `feat/diarization-buildout` (03546ff), with the identity layer removed:
the engines emit `{start, end, local_speaker}` only. Identity (CAM++ match against the persistent
voiceprint store) stays in VFTE. See `diarize_only.py` for the seam and `README.md` for the boundary.
"""
from .base import Segment, StreamingDiarizer

__all__ = ["Segment", "StreamingDiarizer"]
