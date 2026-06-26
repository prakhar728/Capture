"""Engine selection (ported from the donor's test_diarizer_factory, repointed to build_diarizer).

Runs in the torch-free env: both engine modules import only numpy+base (their torch stacks load
lazily), so the factory can construct either without diart/diarizen installed.
"""
import builtins

import pytest

from diarization import config, factory
from diarization.diart_engine import DiartDiarizer
from diarization.diarizen_engine import DiariZenDiarizer
from diarization.factory import DiarizerUnavailable


def test_selects_diarizen(monkeypatch):
    monkeypatch.setattr(config, "DIARIZATION_ENGINE", "diarizen")
    assert isinstance(factory.build_diarizer(), DiariZenDiarizer)


def test_selects_diart(monkeypatch):
    monkeypatch.setattr(config, "DIARIZATION_ENGINE", "diart")
    assert isinstance(factory.build_diarizer(), DiartDiarizer)


def test_unknown_engine_unavailable(monkeypatch):
    monkeypatch.setattr(config, "DIARIZATION_ENGINE", "bogus")
    with pytest.raises(DiarizerUnavailable):
        factory.build_diarizer()


def test_remote_without_url_unavailable(monkeypatch):
    monkeypatch.setattr(config, "DIARIZATION_ENGINE", "remote")
    monkeypatch.setattr(config, "DIARIZER_REMOTE_URL", "")
    with pytest.raises(DiarizerUnavailable):
        factory.build_diarizer()


def test_missing_engine_venv_is_unavailable_not_raw_importerror(monkeypatch):
    # If the engine module can't import (missing venv/deps), the factory must surface a clean
    # DiarizerUnavailable, not let an ImportError escape.
    monkeypatch.setattr(config, "DIARIZATION_ENGINE", "diarizen")
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if "diarizen_engine" in name:
            raise ImportError("simulated: diarizen venv not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(DiarizerUnavailable):
        factory.build_diarizer()
