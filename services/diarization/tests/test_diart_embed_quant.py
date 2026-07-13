"""Axis B — CAPTURE_DIART_EMBED_QUANT=dynamic int8-quantizes diart's embedder.

Pins the new behavior in DiartDiarizer:
  - `_quantize_embedder_dynamic(emb)` replaces `emb.model` (a torch module) with a
    PyTorch dynamic-int8 copy (Linear-only) IN PLACE, and raises if not loaded.
  - `_build_pipeline` calls it ONLY when CAPTURE_DIART_EMBED_QUANT.lower()=="dynamic".

Torch-only (no real pyannote/wespeaker load, no network): the static method runs
real `quantize_dynamic` on a tiny fake embedder; the dispatch test stubs diart's
heavy model factories so we exercise the flag gate without loading models.

Skipped unless diart+torch are importable (main .venv is torch-free — run in the
diart eval venv).
"""
from __future__ import annotations

import pytest

pytest.importorskip("torch", reason="torch-free .venv; run in the diart venv")
pytest.importorskip("diart", reason="diart not installed; run in the diart venv")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from diarization.diart_engine import DiartDiarizer  # noqa: E402


@pytest.fixture(autouse=True)
def _restore_quant_engine():
    """`_quantize_embedder_dynamic` mutates the process-global quantized engine to a
    supported backend (fbgemm/qnnpack) so int8 prepack works. Snapshot and restore it
    so this test never leaks that global into sibling tests."""
    prev = torch.backends.quantized.engine
    yield
    torch.backends.quantized.engine = prev


class _FakeEmb:
    """Mirrors diart.models.EmbeddingModel's relevant surface: a `.model` attribute
    holding the underlying torch module that the pipeline calls."""

    def __init__(self, module):
        self.model = module


def _tiny_module() -> nn.Module:
    return nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 4))


# ── the static quant method ───────────────────────────────────────────────

def test_quantize_embedder_dynamic_converts_linear_to_int8():
    emb = _FakeEmb(_tiny_module())
    before = emb.model

    DiartDiarizer._quantize_embedder_dynamic(emb)

    assert emb.model is not before, "should replace emb.model with the quantized copy"
    linears = [m for m in emb.model.modules()
               if isinstance(m, torch.nn.quantized.dynamic.Linear)]
    assert len(linears) == 2, f"both Linear layers should be dynamic-quantized, got {linears}"
    for lin in linears:
        assert lin.weight().dtype == torch.qint8
    # no plain fp32 nn.Linear should survive the swap
    assert not any(type(m) is nn.Linear for m in emb.model.modules())


def test_quantize_embedder_dynamic_raises_when_model_none():
    emb = _FakeEmb(None)
    with pytest.raises(RuntimeError, match="not loaded"):
        DiartDiarizer._quantize_embedder_dynamic(emb)


# ── the flag gate in _build_pipeline ──────────────────────────────────────

@pytest.fixture
def _stub_pipeline(monkeypatch):
    """Stub diart's heavy loads so _build_pipeline runs to the quant gate without any
    real model load or network. Returns a call-recorder for _quantize_embedder_dynamic."""
    import diart
    from diart import models as dm

    seg_sentinel = object()
    emb_sentinel = _FakeEmb(_tiny_module())

    monkeypatch.setattr(dm.SegmentationModel, "from_pretrained",
                        staticmethod(lambda *a, **k: seg_sentinel))
    monkeypatch.setattr(dm.EmbeddingModel, "from_pretrained",
                        staticmethod(lambda *a, **k: emb_sentinel))
    monkeypatch.setattr(DiartDiarizer, "_require_loaded", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(diart, "SpeakerDiarizationConfig", lambda **k: ("cfg", k))
    monkeypatch.setattr(diart, "SpeakerDiarization", lambda cfg: ("pipeline", cfg))

    calls: list = []
    monkeypatch.setattr(DiartDiarizer, "_quantize_embedder_dynamic",
                        staticmethod(lambda e: calls.append(e)))

    # offline=False → _enforce_offline_env is a no-op (no env mutation)
    return DiartDiarizer(offline=False), emb_sentinel, calls


@pytest.mark.parametrize("flag", ["dynamic", "DYNAMIC", "Dynamic"])
def test_build_pipeline_quantizes_when_flag_dynamic(monkeypatch, _stub_pipeline, flag):
    diarizer, emb_sentinel, calls = _stub_pipeline
    monkeypatch.setenv("CAPTURE_DIART_EMBED_QUANT", flag)

    out = diarizer._build_pipeline()

    assert out[0] == "pipeline"
    assert calls == [emb_sentinel], "quant must fire (case-insensitively) on the loaded embedder"


@pytest.mark.parametrize("flag_env", [None, "", "static", "fp32", "1", "true"])
def test_build_pipeline_skips_quant_when_flag_not_dynamic(monkeypatch, _stub_pipeline, flag_env):
    diarizer, _emb, calls = _stub_pipeline
    if flag_env is None:
        monkeypatch.delenv("CAPTURE_DIART_EMBED_QUANT", raising=False)
    else:
        monkeypatch.setenv("CAPTURE_DIART_EMBED_QUANT", flag_env)

    diarizer._build_pipeline()

    assert calls == [], f"quant must NOT fire for CAPTURE_DIART_EMBED_QUANT={flag_env!r}"
