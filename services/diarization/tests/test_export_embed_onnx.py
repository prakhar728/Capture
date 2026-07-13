"""Torch-free-ish unit test for the Axis C1 ONNX export tool's pure wiring (no model load / no network).

The real fp32-parity gate (cosine >= 0.9999 vs torch) runs in the tool itself against the actual
wespeaker weights — see ``tools/export_embed_onnx.py::parity`` (logged PASS cos=1.0 in
OBSERVATIONS-track-C.md). This test pins only the export-shape contract that must not silently drift:
``_ResnetOnly`` must call ``resnet(fbank, weights=<kw>)`` and return the SECOND tuple element (the
embedding), because pyannote's resnet returns ``(logits_placeholder, embedding)`` and diart consumes
``[1]``. A regression here (wrong index / positional weights) would export a wrong graph that the
heavier parity run would catch late — this catches it in milliseconds.
"""
import torch

from tools.export_embed_onnx import _ResnetOnly


class _FakeResnet(torch.nn.Module):
    """Mimics pyannote resnet's ``(placeholder, embedding)`` 2-tuple return and records the call."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, fbank, weights=None):
        self.calls.append((tuple(fbank.shape), None if weights is None else tuple(weights.shape)))
        placeholder = torch.tensor(0.0)
        embedding = fbank.mean(dim=1)  # (batch, 80) stand-in for (batch, 256)
        return placeholder, embedding


def test_resnet_only_returns_embedding_not_placeholder():
    fake = _FakeResnet()
    net = _ResnetOnly(fake).eval()
    fbank = torch.randn(1, 498, 80)
    weights = torch.rand(1, 63)
    out = net(fbank, weights)
    # must be the embedding (second element), never the scalar placeholder (first)
    assert out.shape == (1, 80), f"expected the embedding tuple[1], got {tuple(out.shape)}"
    assert out.dim() == 2


def test_resnet_only_passes_weights_as_keyword():
    fake = _FakeResnet()
    net = _ResnetOnly(fake).eval()
    fbank = torch.randn(2, 100, 80)
    weights = torch.rand(2, 20)
    net(fbank, weights)
    assert fake.calls == [((2, 100, 80), (2, 20))], "resnet must receive (fbank, weights=weights)"
