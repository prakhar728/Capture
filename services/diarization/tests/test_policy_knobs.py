"""Track 0 — policy/tuning knob surface (diart step/latency/models + diarizen model + launcher).

Torch-free: the factory constructs DiartDiarizer without loading torch (models load lazily in
_build_pipeline), so these assert only that the configured knobs reach the engine's attributes.
Knobs are module-level env reads in config.py; per README "Test robustness" we monkeypatch the
RESOLVED config.<ATTR> (never importlib.reload) and assert the factory used it.
"""
from __future__ import annotations

import os
import subprocess
import sys

from diarization import config, factory


def _config_attr_in_fresh_process(attr: str, env: dict) -> str:
    """Import config in a clean subprocess (env applied) and print the resolved attr.

    Avoids importlib.reload in-process (README "Test robustness" — reload is fragile with
    module-level singletons). A fresh interpreter re-runs config.py's env reads from scratch.
    """
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # services/diarization
    code = f"from diarization import config; print(config.{attr})"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=here, env={**os.environ, **env}, capture_output=True, text=True, check=True,
    )
    return proc.stdout.strip()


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


def test_diarizen_model_knob():
    """DiariZen model id is env-configurable (Track A's swap seam); default = the BUT-FIT id,
    and the engine module constant flows from config (no separate hardcode)."""
    from diarization import diarizen_engine

    # default (no env override)
    assert config.DIARIZEN_MODEL == "BUT-FIT/diarizen-wavlm-large-s80-md"
    # the engine constant is wired to config — not an independent hardcode
    assert diarizen_engine.DIARIZEN_MODEL == config.DIARIZEN_MODEL

    # env override reaches the resolved config value (fresh-process import)
    resolved = _config_attr_in_fresh_process(
        "DIARIZEN_MODEL", {"CAPTURE_DIARIZEN_MODEL": "/models/ours.pt"}
    )
    assert resolved == "/models/ours.pt"


def test_run_policy_sets_env():
    """run_policy.sh sources the named policy file and exports CAPTURE_RUN_ID before exec."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # services/diarization
    script = os.path.join(here, "run_policy.sh")
    proc = subprocess.run(
        ["bash", script, "env"],
        cwd=here,
        env={**os.environ, "CAPTURE_POLICY": "test-diart-step1"},
        capture_output=True, text=True, check=True,
    )
    out = proc.stdout
    assert "CAPTURE_DIART_STEP=1.0" in out
    assert "CAPTURE_RUN_ID=test-diart-step1" in out
