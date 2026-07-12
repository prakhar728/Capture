"""diart offline model-load fix — the sweep-CVM 'NoneType has no attribute to' root cause.

Two torch-free guards (DiartDiarizer imports torch only lazily in _build_pipeline):

1. _enforce_offline_env HARD-SETS HF_HUB_OFFLINE, overriding a pre-set "0". The old code used
   os.environ.setdefault(...), which was a SILENT no-op whenever deploy/Dockerfile.diart pre-set
   HF_HUB_OFFLINE=0 → offline never engaged → pyannote resolved the gated segmentation model online at
   runtime → on a container without egress/token it returned None → diart crashed on None.to(device).

2. _require_loaded forces diart's lazy load and raises an ACTIONABLE error when the model resolves to
   None (pyannote's swallow-and-return-None), instead of the cryptic deep-diart None.to(device).
"""
from __future__ import annotations

import pytest

from diarization.diart_engine import DiartDiarizer


def test_enforce_offline_env_hard_sets_over_image_default(monkeypatch):
    """The exact regression: the image ENV pre-sets HF_HUB_OFFLINE=0 — offline mode must still win
    (default toggle, i.e. CAPTURE_DIART_OFFLINE unset → treated as "1")."""
    monkeypatch.delenv("CAPTURE_DIART_OFFLINE", raising=False)  # default = offline
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")          # what deploy/Dockerfile.diart bakes
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")

    DiartDiarizer(offline=True)._enforce_offline_env()

    assert __import__("os").environ["HF_HUB_OFFLINE"] == "1"
    assert __import__("os").environ["TRANSFORMERS_OFFLINE"] == "1"


def test_enforce_offline_env_noop_when_online(monkeypatch):
    """offline=False must not silently force offline (keep the caller's explicit online choice)."""
    monkeypatch.delenv("CAPTURE_DIART_OFFLINE", raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    DiartDiarizer(offline=False)._enforce_offline_env()
    assert __import__("os").environ["HF_HUB_OFFLINE"] == "0"


def test_env_toggle_forces_online_even_when_offline_true(monkeypatch):
    """CAPTURE_DIART_OFFLINE=0 is the master switch → ONLINE, overriding offline=True. Needed because
    the current diart image has no complete baked cache (offline → LocalEntryNotFoundError); the sweep
    + live service load pyannote online with HF_TOKEN. _enforce_offline_env must leave HF_HUB_OFFLINE
    untouched (stays at the image's "0") so huggingface_hub resolves online."""
    monkeypatch.setenv("CAPTURE_DIART_OFFLINE", "0")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")

    d = DiartDiarizer(offline=True)
    assert d._offline_effective() is False             # env overrides the constructor's offline=True
    d._enforce_offline_env()
    assert __import__("os").environ["HF_HUB_OFFLINE"] == "0"   # NOT forced to "1" → online allowed


def test_offline_effective_default_and_toggle(monkeypatch):
    monkeypatch.delenv("CAPTURE_DIART_OFFLINE", raising=False)
    assert DiartDiarizer(offline=True)._offline_effective() is True    # default = offline
    assert DiartDiarizer(offline=False)._offline_effective() is False  # explicit online
    monkeypatch.setenv("CAPTURE_DIART_OFFLINE", "1")
    assert DiartDiarizer(offline=True)._offline_effective() is True
    monkeypatch.setenv("CAPTURE_DIART_OFFLINE", "0")
    assert DiartDiarizer(offline=True)._offline_effective() is False   # master switch → online


class _FakeLazyModel:
    """Mirrors diart.models.LazyModel: .load() populates .model with get_model()'s result, which is
    None when pyannote's Model.from_pretrained swallows a load failure."""

    def __init__(self, resolved):
        self._resolved = resolved
        self.model = None
        self.load_calls = 0

    def load(self):
        self.load_calls += 1
        self.model = self._resolved


def test_require_loaded_raises_actionable_on_none(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    fake = _FakeLazyModel(resolved=None)               # from_pretrained → None (the bug)
    with pytest.raises(RuntimeError) as ei:
        DiartDiarizer._require_loaded("segmentation", fake)
    msg = str(ei.value)
    assert "segmentation" in msg                       # names which model failed
    assert "HF_HUB_OFFLINE=1" in msg                   # surfaces the offline state
    assert "baked" in msg or "HF_TOKEN" in msg         # tells the operator how to fix
    assert fake.load_calls == 1                         # it actually forced the load (warm), not assumed


def test_require_loaded_passes_when_model_present():
    fake = _FakeLazyModel(resolved=object())           # a real model resolved
    DiartDiarizer._require_loaded("embedding", fake)    # must not raise
    assert fake.load_calls == 1
    assert fake.model is not None
