#!/usr/bin/env python3
"""Axis C1 (DIART-LIVE-ENGINE-ABLATIONS) — export diart's wespeaker embedder to ONNX + fp32 parity.

**Why resnet-only (not the whole waveform->embedding graph).** pyannote's ``WeSpeakerResNet34.forward``
is ``resnet(compute_fbank(waveforms), weights)[1]``. ``compute_fbank`` is Kaldi fbank via
``torchaudio.compliance.kaldi.fbank`` under a ``vmap`` — the ONNX tracer chokes on it
("Unsupported value kind: Tensor"). But that seam is a gift: fbank is cheap + the ResNet is the
Conv-heavy cost we want in int8. So we export ONLY ``m.resnet`` (fbank features -> embedding) and keep
fbank as exact fp32 torch in the diart adapter (C3). int8 then hits exactly the expensive Conv while
the feature extraction stays bit-identical to the fp32 engine.

Exported graph:
  inputs : fbank (batch, T, 80) float32, weights (batch, frames) float32
  output : embedding (batch, 256) float32
dynamic axes on batch / T / frames. The resnet's statistics-pooling interpolates ``weights`` to the
fbank time-resolution; tracing bakes the interpolate branch (weights count != fbank T), which
generalizes for every real call (diart passes segmentation-resolution weights, never fbank-resolution).

C2 quantizes this ONNX to int8 (onnxruntime). Parity gate: cosine(onnx, torch) >= 0.9999 across span
lengths on random input — the fp32 export must reproduce torch before we trust a quantized derivative.

Run (DIART venv, from services/diarization/, online model load):
    HF_TOKEN=hf_... CAPTURE_DIART_OFFLINE=0 \
      .venv-diart/bin/python tools/export_embed_onnx.py --out artifacts/wespeaker_resnet34.onnx
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

SR = 16_000
EMB_MODEL = "pyannote/wespeaker-voxceleb-resnet34-LM"


def load_embedder():
    """Load diart's wespeaker embedder as a bare eval() torch module (has ``.compute_fbank`` + ``.resnet``)."""
    from diart import models as dm

    emb = dm.EmbeddingModel.from_pretrained(EMB_MODEL, use_hf_token=os.environ.get("HF_TOKEN"))
    emb.load()
    module = emb.model
    if module is None:
        raise RuntimeError("embedding model failed to load (need CAPTURE_DIART_OFFLINE=0 + HF_TOKEN)")
    return module.eval()


class _ResnetOnly(torch.nn.Module):
    """Pin resnet(fbank, weights) -> embedding (the [1] of the 2-tuple) with named inputs for ONNX."""

    def __init__(self, resnet: torch.nn.Module):
        super().__init__()
        self.resnet = resnet

    def forward(self, fbank: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return self.resnet(fbank, weights=weights)[1]


def export(module: torch.nn.Module, out_path: str, opset: int = 17) -> None:
    net = _ResnetOnly(module.resnet).eval()
    # 5 s window (diart's cfg.duration) -> fbank (1, 498, 80). CRITICAL: trace with weights frames
    # DELIBERATELY != the resnet's internal feature-frame count (~63 for 5 s). StatsPool only emits its
    # F.interpolate(weights, size=num_frames) node when ``num_frames != num_weights`` at trace time; tracing
    # with matching counts bakes the NO-interpolate branch → the graph then broadcast-fails at runtime
    # whenever real diart passes 63-frame weights against a different-length feature map (63-by-293). Using
    # a mismatched count here bakes the interpolate branch, and its ``size`` derives from the dynamic
    # feature axis → it generalizes to every span length. (parity() below guards this with fixed weights.)
    fbank = module.compute_fbank(torch.randn(1, 1, 5 * SR))
    weights = torch.rand(1, 100)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    torch.onnx.export(
        net,
        (fbank, weights),
        out_path,
        input_names=["fbank", "weights"],
        output_names=["embedding"],
        dynamic_axes={
            "fbank": {0: "batch", 1: "T"},
            "weights": {0: "batch", 1: "frames"},
            "embedding": {0: "batch"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )
    print(f"EXPORTED {out_path} (opset {opset}) — resnet-only (fbank->embedding)")


def parity(module: torch.nn.Module, out_path: str, gate: float = 0.9999) -> int:
    import onnxruntime as ort

    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    # FIXED 63-frame weights across ALL span lengths — this is what real diart does (segmentation-res
    # weights vs a variable feature map), so it exercises the StatsPool interpolate path. (An earlier
    # version matched weights to each length and silently passed the un-interpolated graph.)
    cases = [(1 * SR, 63), (3 * SR, 63), (5 * SR, 63), (8 * SR, 63)]  # (samples, weights-frames)
    worst = 1.0
    for samples, frames in cases:
        wave = torch.randn(1, 1, samples)
        weights = torch.rand(1, frames)
        fbank = module.compute_fbank(wave)
        with torch.no_grad():
            ref = module.resnet(fbank, weights=weights)[1].cpu().numpy()
        got = sess.run(
            ["embedding"],
            {"fbank": fbank.numpy().astype(np.float32), "weights": weights.numpy().astype(np.float32)},
        )[0]
        cos = float(
            np.dot(ref.ravel(), got.ravel())
            / (np.linalg.norm(ref.ravel()) * np.linalg.norm(got.ravel()) + 1e-12)
        )
        max_abs = float(np.max(np.abs(ref - got)))
        worst = min(worst, cos)
        print(f"PARITY samples={samples:6d} frames={frames:3d} cos={cos:.6f} max_abs={max_abs:.2e}")
    ok = worst >= gate
    print(f"{'PASS' if ok else 'FAIL'} worst_cos={worst:.6f} (gate >= {gate})")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="export diart wespeaker resnet -> ONNX + fp32 parity")
    ap.add_argument("--out", default="artifacts/wespeaker_resnet34.onnx")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--skip-parity", action="store_true")
    args = ap.parse_args(argv)

    module = load_embedder()
    export(module, args.out, args.opset)
    if args.skip_parity:
        return 0
    return parity(module, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
