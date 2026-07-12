"""DIART-SWEEP passthrough EFFECT — a policy cell's env values must actually take effect.

The failure mode this guards: a cell "sets the env var" but the running process ignores it
(env present != effect). So we assert the OBSERVED chain env -> resolved config -> constructed
engine, not the mere presence of an env var.

Torch-free (same as test_policy_knobs.py): DiartDiarizer stores step/latency and loads models
lazily, so the factory can be constructed and inspected without torch. We reuse that file's two
proven patterns and do NOT modify it:
  - fresh-process config import (never importlib.reload — module-level env reads),
  - monkeypatch the RESOLVED config.<ATTR> then assert the factory threaded it into the engine.

Cells swept in EVERY knob (step/latency/OMP/batch): test-diart-0.5-2-1 vs test-diart-1.0-4-1.
Expected values are PARSED from the cell file so this test tracks the cells (no blind hardcode).

Scope note on batch: DiartDiarizer does NOT consume batch (it's a DiariZen/perf knob), so there is
no engine-level batch effect to assert for diart. The correct-scope assertion for batch is that
config.DIARIZEN_BATCH RESOLVES from the cell env — which we do assert below.
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

from diarization import config, factory

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # services/diarization
POLICIES_DIR = os.path.join(HERE, "policies")

# The two cells that differ in EVERY knob.
CELLS = ["test-diart-0.5-2-1", "test-diart-1.0-4-1"]


def _parse_cell(name: str) -> dict:
    """Parse a policy cell's KEY=VALUE lines (skip comments/blanks) into a dict."""
    path = os.path.join(POLICIES_DIR, f"{name}.env")
    env: dict[str, str] = {}
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            env[key.strip()] = val.strip()
    return env


def _config_attr_in_fresh_process(attr: str, env: dict) -> str:
    """Import config in a clean subprocess (cell env applied) and print the resolved attr.

    Mirrors test_policy_knobs._config_attr_in_fresh_process — a fresh interpreter re-runs config.py's
    module-level env reads from scratch, the way the container starts a fresh process per cell.
    """
    code = f"from diarization import config; print(config.{attr})"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=HERE, env={**os.environ, **env}, capture_output=True, text=True, check=True,
    )
    return proc.stdout.strip()


@pytest.mark.parametrize("cell", CELLS)
def test_cell_env_resolves_into_config(cell):
    """A cell's env values, applied to a FRESH process, must RESOLVE into config (not be ignored).

    Expected values are parsed FROM the cell file so the assertion tracks whatever the cell holds.
    """
    env = _parse_cell(cell)
    # Sanity: the cell actually carries every knob we're proving passes through.
    for key in ("CAPTURE_DIART_STEP", "CAPTURE_DIART_LATENCY", "CAPTURE_DIARIZEN_BATCH"):
        assert key in env, f"{cell} missing {key}"

    expected_step = float(env["CAPTURE_DIART_STEP"])
    expected_latency = float(env["CAPTURE_DIART_LATENCY"])
    expected_batch = int(env["CAPTURE_DIARIZEN_BATCH"])

    assert float(_config_attr_in_fresh_process("DIART_STEP", env)) == expected_step
    assert float(_config_attr_in_fresh_process("DIART_LATENCY", env)) == expected_latency
    # batch: correct scope is config-resolution (diart engine never consumes it — see module docstring).
    assert int(_config_attr_in_fresh_process("DIARIZEN_BATCH", env)) == expected_batch


@pytest.mark.parametrize("cell", CELLS)
def test_cell_config_is_threaded_into_engine(cell, monkeypatch):
    """The resolved config must be THREADED INTO the engine: factory.build_diarizer() returns a
    DiartDiarizer whose observed _step/_latency equal the cell's values (observed-config, not assertEnv).
    """
    env = _parse_cell(cell)
    expected_step = float(env["CAPTURE_DIART_STEP"])
    expected_latency = float(env["CAPTURE_DIART_LATENCY"])

    # Monkeypatch the RESOLVED config attrs (per test_policy_knobs pattern), then let the factory build.
    monkeypatch.setattr(config, "DIARIZATION_ENGINE", "diart")
    monkeypatch.setattr(config, "DIART_STEP", expected_step)
    monkeypatch.setattr(config, "DIART_LATENCY", expected_latency)

    d = factory.build_diarizer()

    assert d._step == expected_step
    assert d._latency == expected_latency


def test_cells_actually_differ_in_every_knob():
    """Guard the guard: the two cells must differ in step, latency AND batch/threads, so a passthrough
    break can't hide behind two cells that happen to share values."""
    a, b = (_parse_cell(c) for c in CELLS)
    assert a["CAPTURE_DIART_STEP"] != b["CAPTURE_DIART_STEP"]
    assert a["CAPTURE_DIART_LATENCY"] != b["CAPTURE_DIART_LATENCY"]
    assert a["OMP_NUM_THREADS"] != b["OMP_NUM_THREADS"]
