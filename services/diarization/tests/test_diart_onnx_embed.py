"""Independent behavior test for the Axis-C3 int8-ONNX embedder adapter (``diart_onnx_embed``).

Pins the REAL runtime behavior of ``OnnxResnetEmbedder`` — a drop-in for diart's
``EmbeddingModel.model`` — against the actual int8-static ONNX artifact, with NO pyannote /
wespeaker load and NO network:

- a tiny FAKE fbank module supplies ``compute_fbank`` -> ``(1, T, 80)`` fp32, so the ONNX
  resnet session runs for real via onnxruntime and we assert a finite ``(1, 256)`` embedding;
- the ``weights=None`` path (uniform 63-frame weights) is exercised for real;
- the ctor raises ``FileNotFoundError`` when the onnx path is missing;
- a light gate test on ``_build_pipeline``: CAPTURE_DIART_EMBED_INT8 swaps in the adapter and
  wins over the Axis-B CAPTURE_DIART_EMBED_QUANT=dynamic flag when both are set.

Skipped unless torch + onnxruntime are importable (main .venv is bare — run in .venv-diart).
"""
from __future__ import annotations

import os

import pytest

pytest.importorskip("torch", reason="torch-free .venv; run in the diart venv")
pytest.importorskip("onnxruntime", reason="onnxruntime not installed; run in the diart venv")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from diarization.diart_onnx_embed import OnnxResnetEmbedder, _DEFAULT_WEIGHTS_FRAMES  # noqa: E402

# artifacts/ lives at the service root, one level up from tests/
_ARTIFACT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "artifacts",
    "wespeaker_resnet34.int8-static.onnx",
)

pytestmark = pytest.mark.skipif(
    not os.path.exists(_ARTIFACT), reason=f"int8-static onnx artifact missing: {_ARTIFACT}"
)

_T = 498  # ~5s window of Kaldi fbank frames (80-dim)


class _FakeFbank(nn.Module):
    """Stands in for the retained fp32 pyannote module: only ``compute_fbank`` is used.

    Records the waveform it was handed and returns a deterministic ``(1, T, 80)`` fp32 tensor,
    so the adapter's ONNX resnet runs for real without loading pyannote or hitting the network."""

    def __init__(self, T: int = _T):
        super().__init__()
        self.T = T
        self.calls: list = []

    def compute_fbank(self, waveform: torch.Tensor) -> torch.Tensor:
        self.calls.append(tuple(waveform.shape))
        g = torch.Generator().manual_seed(0)
        return torch.randn(1, self.T, 80, generator=g)


def _adapter(T: int = _T) -> tuple[OnnxResnetEmbedder, _FakeFbank]:
    fb = _FakeFbank(T)
    return OnnxResnetEmbedder(fb, _ARTIFACT), fb


# ── real ONNX forward ──────────────────────────────────────────────────────

def test_forward_returns_finite_256d_embedding():
    emb, fb = _adapter()
    waveform = torch.randn(1, 1, 16000)  # (batch, channel, samples) ~1s @16k
    weights = torch.ones(1, _DEFAULT_WEIGHTS_FRAMES)

    out = emb.forward(waveform, weights)

    assert isinstance(out, torch.Tensor), f"must return a torch.Tensor, got {type(out)}"
    assert out.shape == (1, 256), f"embedding must be (1, 256), got {tuple(out.shape)}"
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all(), "embedding must be finite (no NaN/Inf)"
    assert out.abs().sum().item() > 0, "embedding must not be all-zeros"
    # the adapter must actually route the waveform through compute_fbank
    assert fb.calls == [(1, 1, 16000)], f"compute_fbank must receive the waveform, got {fb.calls}"


def test_forward_weights_none_uses_uniform_and_returns_256d():
    emb, _ = _adapter()
    waveform = torch.randn(1, 1, 16000)

    out = emb.forward(waveform, None)  # None -> uniform 63-frame weights inside the adapter

    assert out.shape == (1, 256), f"weights=None path must return (1, 256), got {tuple(out.shape)}"
    assert torch.isfinite(out).all()


def test_forward_output_preserves_waveform_device():
    emb, _ = _adapter()
    waveform = torch.randn(1, 1, 16000)  # cpu
    out = emb.forward(waveform)
    assert out.device == waveform.device


def test_session_is_lazy_and_cached():
    emb, _ = _adapter()
    assert emb._session is None, "session must not be built until first forward"
    emb.forward(torch.randn(1, 1, 16000))
    first = emb._session
    assert first is not None, "session must be created on first forward"
    emb.forward(torch.randn(1, 1, 16000))
    assert emb._session is first, "session must be reused, not rebuilt per call"


# ── real onnx numerical parity against a direct session run ────────────────

def test_forward_matches_direct_onnx_run():
    """The adapter's output must equal a hand-rolled onnxruntime run on the SAME fbank —
    i.e. it genuinely feeds the ONNX resnet (not a stand-in like the fbank mean)."""
    import onnxruntime as ort

    emb, fb = _adapter()
    waveform = torch.randn(1, 1, 16000)
    out = emb.forward(waveform, None)

    fbank = fb.compute_fbank(waveform).numpy().astype(np.float32)  # deterministic (seed 0)
    sess = ort.InferenceSession(_ARTIFACT, providers=["CPUExecutionProvider"])
    ref = sess.run(
        ["embedding"],
        {"fbank": fbank, "weights": np.ones((1, _DEFAULT_WEIGHTS_FRAMES), dtype=np.float32)},
    )[0]

    np.testing.assert_allclose(out.numpy(), ref, rtol=1e-4, atol=1e-4)


# ── missing-artifact guard ─────────────────────────────────────────────────

def test_missing_onnx_raises_filenotfound(tmp_path):
    missing = str(tmp_path / "nope.onnx")
    with pytest.raises(FileNotFoundError, match="CAPTURE_DIART_EMBED_INT8"):
        OnnxResnetEmbedder(_FakeFbank(), missing)


# ── engine dispatch: INT8 flag swaps in the adapter and beats the QUANT flag ─

@pytest.fixture
def _stub_pipeline(monkeypatch):
    """Stub diart's heavy loads so _build_pipeline runs to the embed-swap gate with no real
    model load / network. Returns (diarizer, emb_sentinel, quant_calls)."""
    pytest.importorskip("diart", reason="diart not installed; run in the diart venv")
    import diart
    from diart import models as dm
    from diarization.diart_engine import DiartDiarizer

    class _FakeEmb:
        def __init__(self, module):
            self.model = module

    emb_sentinel = _FakeEmb(nn.Identity())
    seg_sentinel = object()

    monkeypatch.setattr(dm.SegmentationModel, "from_pretrained",
                        staticmethod(lambda *a, **k: seg_sentinel))
    monkeypatch.setattr(dm.EmbeddingModel, "from_pretrained",
                        staticmethod(lambda *a, **k: emb_sentinel))
    monkeypatch.setattr(DiartDiarizer, "_require_loaded", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(diart, "SpeakerDiarizationConfig", lambda **k: ("cfg", k))
    monkeypatch.setattr(diart, "SpeakerDiarization", lambda cfg: ("pipeline", cfg))

    quant_calls: list = []
    monkeypatch.setattr(DiartDiarizer, "_quantize_embedder_dynamic",
                        staticmethod(lambda e: quant_calls.append(e)))

    return DiartDiarizer(offline=False), emb_sentinel, quant_calls


def test_build_pipeline_swaps_in_onnx_adapter_on_int8_flag(monkeypatch, _stub_pipeline):
    diarizer, emb, quant_calls = _stub_pipeline
    monkeypatch.setenv("CAPTURE_DIART_EMBED_INT8", _ARTIFACT)
    monkeypatch.delenv("CAPTURE_DIART_EMBED_QUANT", raising=False)

    out = diarizer._build_pipeline()

    assert out[0] == "pipeline"
    assert isinstance(emb.model, OnnxResnetEmbedder), "int8 flag must swap emb.model to the adapter"
    assert emb.model._onnx_path == _ARTIFACT
    assert quant_calls == [], "int8 path must NOT also run the Axis-B dynamic quant"


def test_int8_flag_wins_over_quant_flag_when_both_set(monkeypatch, _stub_pipeline):
    diarizer, emb, quant_calls = _stub_pipeline
    monkeypatch.setenv("CAPTURE_DIART_EMBED_INT8", _ARTIFACT)
    monkeypatch.setenv("CAPTURE_DIART_EMBED_QUANT", "dynamic")

    diarizer._build_pipeline()

    assert isinstance(emb.model, OnnxResnetEmbedder), "int8 ONNX must win when both flags are set"
    assert quant_calls == [], "dynamic quant must be skipped (elif) when int8 flag is set"


def test_build_pipeline_no_swap_when_int8_unset(monkeypatch, _stub_pipeline):
    diarizer, emb, quant_calls = _stub_pipeline
    monkeypatch.delenv("CAPTURE_DIART_EMBED_INT8", raising=False)
    monkeypatch.delenv("CAPTURE_DIART_EMBED_QUANT", raising=False)
    before = emb.model

    diarizer._build_pipeline()

    assert emb.model is before, "no embed-quant flag → emb.model untouched"
    assert quant_calls == []
