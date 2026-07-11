"""Track 0 — policy/tuning knob surface (diart step/latency/models + diarizen model + launcher).

Torch-free: the factory constructs DiartDiarizer without loading torch (models load lazily in
_build_pipeline), so these assert only that the configured knobs reach the engine's attributes.
Knobs are module-level env reads in config.py; per README "Test robustness" we monkeypatch the
RESOLVED config.<ATTR> (never importlib.reload) and assert the factory used it.
"""
from __future__ import annotations

from diarization import config, factory


def test_factory_reads_diart_knobs(monkeypatch):
    """factory.build_diarizer() must thread the resolved DIART_STEP/DIART_LATENCY into the engine."""
    monkeypatch.setattr(config, "DIARIZATION_ENGINE", "diart")
    monkeypatch.setattr(config, "DIART_STEP", 1.0)
    monkeypatch.setattr(config, "DIART_LATENCY", 1.0)

    d = factory.build_diarizer()

    assert d._step == 1.0
    assert d._latency == 1.0


def test_diart_knob_defaults_are_validated_operating_point():
    """The module defaults (no env override) must remain the validated 0.5 operating point."""
    assert config.DIART_STEP == 0.5
    assert config.DIART_LATENCY == 0.5
    assert config.DIART_SEGMENTATION == "pyannote/segmentation-3.0"
    assert config.DIART_EMBEDDING == "pyannote/wespeaker-voxceleb-resnet34-LM"
