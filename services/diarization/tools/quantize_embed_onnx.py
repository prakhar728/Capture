#!/usr/bin/env python3
"""Axis C2 (DIART-LIVE-ENGINE-ABLATIONS) — int8-quantize the fp32 resnet ONNX (from C1).

Two modes, because the quant KIND decides whether the Conv actually speeds up:
  --mode dynamic : onnxruntime ``quantize_dynamic`` (weight-only int8). Fast to produce, NO calibration.
                   But ORT has no dynamic-quantized Conv kernel -> on this all-Conv ResNet expect ~no
                   RTF win (the same lesson Axis B's PyTorch dynamic taught). Kept as the cheap control.
  --mode static  : onnxruntime ``quantize_static`` with a real-AMI fbank calibration reader ->
                   QLinearConv int8 kernels -> the actual Conv speedup on the CVM's AVX512-VNNI Xeon.
                   This is the path expected to deliver RTF headroom; DER re-measured in C4 (int8 CAN
                   move accuracy where Axis B's Linear-only dynamic could not).

Calibration feeds representative fbank windows from a real AMI meeting (diart's true input distribution)
plus plausible weights; static int8 needs activation ranges, not labels.

Run (DIART venv, from services/diarization/):
    .venv-diart/bin/python tools/quantize_embed_onnx.py \
        --in artifacts/wespeaker_resnet34.onnx --mode static \
        --calib-wav ../../FPM/eval_data/ES2004a.16k.wav --out artifacts/wespeaker_resnet34.int8.onnx
"""
from __future__ import annotations

import argparse
import os

import numpy as np

SR = 16_000
WINDOW_SEC = 5.0


def _fbank_windows(wav_path: str, n: int, hf_token: str | None):
    """Yield ``n`` (fbank, weights) pairs from real audio — diart's true input distribution.

    Loads the pyannote wespeaker module ONLY for its exact ``compute_fbank`` (so calibration fbank ==
    runtime fbank), slices the wav into 5 s windows, and pairs each with a plausible coarse weights
    vector (63 frames, the segmentation-resolution diart passes; pooling interpolates it)."""
    import soundfile as sf
    import torch
    from diart import models as dm

    emb = dm.EmbeddingModel.from_pretrained(
        "pyannote/wespeaker-voxceleb-resnet34-LM", use_hf_token=hf_token
    )
    emb.load()
    module = emb.model.eval()

    audio, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    assert sr == SR, f"need 16k, got {sr}"
    win = int(WINDOW_SEC * SR)
    starts = np.linspace(0, max(0, len(audio) - win), num=n, dtype=int)
    for s in starts:
        chunk = audio[s : s + win]
        if len(chunk) < win:
            chunk = np.pad(chunk, (0, win - len(chunk)))
        wave = torch.from_numpy(chunk).float().reshape(1, 1, -1)
        with torch.no_grad():
            fbank = module.compute_fbank(wave).numpy().astype(np.float32)
        weights = np.random.default_rng(int(s)).random((1, 63)).astype(np.float32)
        yield {"fbank": fbank, "weights": weights}


# Quantize ONLY Conv: the ResNet's Conv layers are both the RTF cost and the only thing we want in
# int8. Leaving the statistics-pooling Mul/MatMul in fp32 also fixes a real bug — quantizing them froze
# the dynamic weights->feature-map interpolation, so the graph broke at runtime with a 63-vs-293 broadcast
# ("axis by a dimension other than 1") whenever the span length differed from the calibration/trace length.
_CONV_ONLY = ["Conv"]


def quantize_dynamic(in_path: str, out_path: str) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic as qd

    qd(in_path, out_path, weight_type=QuantType.QInt8, op_types_to_quantize=_CONV_ONLY)
    print(f"QUANTIZED (dynamic, Conv-only) {out_path}")


def quantize_static(in_path: str, out_path: str, calib_wav: str, n_calib: int, hf_token: str | None) -> None:
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType
    from onnxruntime.quantization import quantize_static as qs

    class _Reader(CalibrationDataReader):
        def __init__(self):
            self._it = iter(list(_fbank_windows(calib_wav, n_calib, hf_token)))

        def get_next(self):
            return next(self._it, None)

    qs(
        in_path,
        out_path,
        _Reader(),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=_CONV_ONLY,
    )
    print(f"QUANTIZED (static, Conv-only, {n_calib} AMI windows, per-channel QDQ) {out_path}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="int8-quantize the resnet ONNX (dynamic|static)")
    ap.add_argument("--in", dest="in_path", default="artifacts/wespeaker_resnet34.onnx")
    ap.add_argument("--out", default=None)
    ap.add_argument("--mode", choices=["dynamic", "static"], required=True)
    ap.add_argument("--calib-wav", default="../../FPM/eval_data/ES2004a.16k.wav")
    ap.add_argument("--n-calib", type=int, default=64)
    args = ap.parse_args(argv)

    out = args.out or args.in_path.replace(".onnx", f".int8-{args.mode}.onnx")
    if args.mode == "dynamic":
        quantize_dynamic(args.in_path, out)
    else:
        quantize_static(args.in_path, out, args.calib_wav, args.n_calib, os.environ.get("HF_TOKEN"))
    sz = os.path.getsize(out) / 1e6
    print(f"OUT {out} ({sz:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
