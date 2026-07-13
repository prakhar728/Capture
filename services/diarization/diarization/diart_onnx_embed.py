"""Axis C3 (DIART-LIVE-ENGINE-ABLATIONS) — int8-ONNX embedder adapter for diart.

Drops into diart's ``EmbeddingModel.model`` slot so the pipeline is unchanged. Splits diart's wespeaker
embedding at the natural seam ``resnet(compute_fbank(waveform), weights)``:
- ``compute_fbank`` stays **exact fp32 torch** (reuses the loaded pyannote module) — Kaldi fbank is cheap
  and not ONNX-traceable, and keeping it fp32 means zero feature drift.
- ``resnet`` (the Conv-heavy cost) runs as the **int8 ONNX** exported in C1/quantized in C2 → the int8
  win lands exactly on the expensive part.

Wired in ``diart_engine._build_pipeline`` behind ``CAPTURE_DIART_EMBED_INT8=<path-to.onnx>`` (the fp32
wespeaker stays default; this flag is the gated live-diart speedup). Live diart is a preview — the TD
post-pass is authoritative — so a small int8 DER drift is acceptable (measured on the CVM in C4).
"""
from __future__ import annotations

import os

import numpy as np
import torch

_DEFAULT_WEIGHTS_FRAMES = 63  # resnet pooling interpolates; a coarse count is fine when diart omits weights


class OnnxResnetEmbedder(torch.nn.Module):
    """``(waveform, weights) -> embedding`` via exact fp32 fbank + int8 ONNX resnet.

    Drop-in for diart's ``EmbeddingModel.model``: it is an ``nn.Module`` (so diart's ``.to(device)`` and
    call work) and returns a torch tensor shaped ``(batch, 256)`` like the fp32 embedder."""

    def __init__(self, fbank_module: torch.nn.Module, onnx_path: str):
        super().__init__()
        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f"CAPTURE_DIART_EMBED_INT8 onnx not found: {onnx_path}")
        # kept ONLY for its exact compute_fbank; its fp32 resnet weights are unused (small RAM cost).
        self._fbank_module = fbank_module
        self._onnx_path = onnx_path
        self._session = None  # lazily created (onnxruntime session is not fork/pickle friendly)

    def _ensure_session(self):
        if self._session is None:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            # Thread control (CVM-critical): onnxruntime spins up its OWN intra-op pool (default =
            # core count) on top of torch's OMP threads → on a 4-vCPU CVM that's ~8 threads fighting
            # 4 cores → thrash that can make int8 SLOWER than fp32 despite faster kernels. Pin the ORT
            # session to CAPTURE_DIART_ONNX_INTRA_THREADS (inter-op serial) so it shares, not doubles,
            # the budget. Unset → ORT default (the original behaviour).
            intra = os.environ.get("CAPTURE_DIART_ONNX_INTRA_THREADS", "").strip()
            if intra:
                opts.intra_op_num_threads = int(intra)
                opts.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                self._onnx_path, sess_options=opts, providers=["CPUExecutionProvider"]
            )
        return self._session

    def forward(self, waveform: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
        session = self._ensure_session()
        with torch.no_grad():
            fbank = self._fbank_module.compute_fbank(waveform)
        inputs = {"fbank": fbank.detach().cpu().numpy().astype(np.float32)}
        if weights is None:
            # the exported graph requires a weights input; uniform weights == unweighted pooling.
            inputs["weights"] = np.ones((fbank.shape[0], _DEFAULT_WEIGHTS_FRAMES), dtype=np.float32)
        else:
            inputs["weights"] = weights.detach().cpu().numpy().astype(np.float32)
        out = self._session.run(["embedding"], inputs)[0]
        return torch.from_numpy(out).float().to(waveform.device)
