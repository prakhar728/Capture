"""DiariZen diarizer (batch WavLM + VBx) — the production *post* engine behind /v1/diarize.

DiariZen is the accuracy winner in the offline bake-off (~22.8% DER; docs/bakeoff-offline.md).
It is offline/batch — there is no incremental output: we accumulate audio in feed() and run the
clip in finish(). That satisfies the C1 StreamingDiarizer contract, which permits feed() to
return an empty list.

It pins torch 2.1.1, which is INCOMPATIBLE with diart's 2.2.2, so it runs in its OWN venv (see
requirements-diarizen.txt) — never alongside diart in one process. The factory keeps the import
lazy and the heavy torch/diarizen stack is loaded only in finish() (decision D1), so importing
this module and driving feed() stays torch-free; the core service venv is unaffected.

Privacy/offline: the model is loaded with HF offline mode engaged (decision D2) so there is no
network egress at runtime — weights must be pre-cached (scripts/prefetch_diarizen_model.py).
Identity always re-embeds segments with the fixed CAM++ ID layer, so DiariZen's internal
embeddings never enter the voiceprint store (the engine-independent-store invariant, C.4).

Windowing (long-meeting RAM/VRAM fix): one-pass decode buffers the whole clip into RAM/VRAM, so
peak memory grows with length (CPU ~15 GB/17 min; GPU ~20 GB VRAM/7 min → OOM on long clips).
When config.DIARIZE_CHUNK_SEC > 0, finish() instead decodes the clip in non-overlapping windows,
freeing each window before the next, so peak memory is bounded to one window. Per-window speaker
labels are arbitrary, so we stitch them into stable global ids (g0, g1, ...) with an *ephemeral*
CAM++ linker (in-memory only — it NEVER reads or writes the voiceprint store). The input/output
contract is unchanged: finish() still returns one {start, end, local_speaker} list over the full
clip; local_speaker is just a stitched g* label, which downstream identity resolves as before.
"""
from __future__ import annotations

import os
import re
import tempfile
import wave
from pathlib import Path

import numpy as np

from diarization import config
from .base import Segment, StreamingDiarizer

DIARIZEN_MODEL = config.DIARIZEN_MODEL

_UNSET = object()  # "embedder not provided" sentinel — distinct from an explicit None (= disabled)


class ClipTooLongError(RuntimeError):
    """Accumulated audio would exceed the engine's clip cap — rejected before the model loads."""


_WAVLM_SRC_RE = re.compile(r'^(\s*wavlm_src\s*=\s*)"([^"]*)"', re.M)


def _localize_wavlm_src(hub: Path) -> None:
    """Make a local hub machine-portable by resolving its config.toml `wavlm_src` against the hub dir.

    DiariZen reads <hub>/config.toml itself (toml.load) and passes model.args.wavlm_src straight into
    the WavLM `torch.load` — so an ABSOLUTE path baked in when the hub was packaged (a specific box)
    breaks the moment the hub is copied to another machine. The hub ships with a BARE filename
    (wavlm_src = "WavLM-Base+.pt"); here we resolve that basename against the hub dir and write the
    absolute path back just before load. Idempotent: a no-op once wavlm_src already points at the
    hub-local file, so a correctly-baked (or read-only) hub is never rewritten. Missing/parse-less
    config is left untouched — DiariZen surfaces the real error.
    """
    cfg = hub / "config.toml"
    if not cfg.is_file():
        return
    text = cfg.read_text()
    m = _WAVLM_SRC_RE.search(text)
    if not m:
        return
    target = str(hub / Path(m.group(2)).name)   # resolve the basename against THIS hub dir
    if m.group(2) == target:
        return                                   # already hub-local — nothing to write
    cfg.write_text(text[:m.start()] + f'{m.group(1)}"{target}"' + text[m.end():])


def _window_bounds(n_samples: int, chunk_samples: int) -> list[tuple[int, int]]:
    """Non-overlapping window (start, end) sample offsets covering n_samples.

    chunk_samples <= 0 or a clip that fits in one window → a single (0, n_samples) window, so the
    caller takes the unchanged single-pass path. The final window absorbs the remainder (it may be
    shorter than chunk_samples) — no zero-length tail.
    """
    if chunk_samples <= 0 or n_samples <= chunk_samples:
        return [(0, n_samples)]
    bounds = []
    start = 0
    while start < n_samples:
        bounds.append((start, min(start + chunk_samples, n_samples)))
        start += chunk_samples
    return bounds


class _EphemeralSpeakerLinker:
    """In-memory cross-window speaker linker — NEVER touches the voiceprint store.

    Maps each window's arbitrary local label to a stable global id (g0, g1, ...) by embedding the
    speaker's audio with the fixed CAM++ embedder and matching it against a running bank of global
    centroids. Reuses fpm.match.classify + Voiceprint centroid math, but persists nothing: it only
    stitches one session's windows together. Names / the store are resolved downstream, unchanged.

    Imports are deferred to construction so merely importing diarizen_engine stays dependency-light
    (the slim remote diarize image carries no fpm.match / fpm.store).
    """

    def __init__(self, embedder, threshold: float):
        from .linker_math import classify, Voiceprint

        self._classify = classify
        self._Voiceprint = Voiceprint
        self._embedder = embedder
        self._threshold = threshold
        self._bank: dict[str, object] = {}
        self._next = 0

    def assign(self, audio: np.ndarray, sample_rate: int) -> str:
        """Return the global id for this speaker's window audio (reuse a match, else mint)."""
        emb = self._embedder.extract(audio, sample_rate) if self._embedder is not None else None
        gid = None
        if emb is not None:
            centroids = {g: vp.centroid for g, vp in self._bank.items() if vp.centroid.size}
            if centroids:
                res = self._classify(emb, centroids)
                # classify already gates MATCH at MATCH_ACCEPT; the extra floor lets
                # DIARIZE_LINK_THRESH raise the bar above it for stricter stitching.
                if res.decision == "MATCH" and res.score >= self._threshold:
                    gid = res.voiceprint_id
        if gid is None:
            gid = self._mint()
        if emb is not None:  # too-short / no-model speakers stay a unique empty-centroid g*
            vp = self._bank[gid]
            vp.add_exemplar(emb)
            vp.recompute_centroid()
        return gid

    def _mint(self) -> str:
        gid = f"g{self._next}"
        self._next += 1
        self._bank[gid] = self._Voiceprint(gid, "_link_", name="")
        return gid


class DiariZenDiarizer(StreamingDiarizer):
    """Batch DiariZen behind the streaming seam: buffer in feed(), decode the clip in finish()."""

    # Capability hint for SessionIdentifier (read via getattr(diarizer, "buffered_batch", False)):
    # this engine emits ALL segments at finish(), so the identify layer must retain the full clip
    # (not a bounded trailing buffer) to re-embed every segment. base.py is intentionally untouched.
    buffered_batch = True

    def __init__(
        self,
        model: str = DIARIZEN_MODEL,
        sample_rate: int = 16_000,
        offline: bool = True,
        max_clip_sec: float | None = None,
        embedder=_UNSET,
    ):
        self._model_name = model
        self._sample_rate = sample_rate
        self._offline = offline
        # cap defaults from config; 0 (or 0.0) disables the guard (unbounded)
        cap = config.DIARIZEN_MAX_CLIP_SEC if max_clip_sec is None else max_clip_sec
        self._max_samples = int(cap * sample_rate) if cap else None
        self._pipeline = None
        # ephemeral linker embedder: _UNSET → lazy-load from config.ID_EMBEDDER_PATH on first use;
        # an explicit value (incl. None) is honored as-is (tests inject a fake; None = no linking).
        self._embedder = embedder
        self._buf: list[np.ndarray] = []
        self._n_samples = 0
        self._started = False

    # ── model loading (lazy: importing this module / feeding must not require torch) ──

    def _load(self):
        if self._offline:
            # no network egress at runtime — weights come from the local HF cache (pre-fetched)
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        # DiariZen's import path can vary by version — try the known ones.
        try:
            from diarizen.pipelines.inference import DiariZenPipeline
        except ImportError:
            from diarizen import DiariZenPipeline  # type: ignore
        # A LOCAL hub dir (our own trained model) can't go through from_pretrained (it does an HF
        # snapshot_download of the id) — construct the pipeline directly, resolving the fixed wespeaker
        # embedder from the local HF cache. An HF repo id still takes the from_pretrained path.
        if os.path.isdir(self._model_name):
            import glob
            hub = Path(self._model_name)
            _localize_wavlm_src(hub)   # portability: resolve wavlm_src against the hub dir (any machine)
            _wesp = sorted(glob.glob(os.path.expanduser(
                "~/.cache/huggingface/hub/models--pyannote--wespeaker-voxceleb-resnet34-LM/snapshots/*/pytorch_model.bin")))
            if not _wesp:
                raise RuntimeError("wespeaker embedder not cached (need pyannote/wespeaker-voxceleb-resnet34-LM)")
            pipeline = DiariZenPipeline(diarizen_hub=hub, embedding_model=_wesp[0])
        else:
            pipeline = DiariZenPipeline.from_pretrained(self._model_name)
        # pyannote pipelines default to CPU — move to the GPU explicitly, else even a CUDA-enabled
        # torch runs the WavLM/VBx passes on CPU. "auto" only goes to cuda when a card is visible,
        # so the CPU image is unaffected (falls to cpu).
        import torch

        want = config.DIARIZEN_DEVICE
        use_cuda = torch.cuda.is_available() if want == "auto" else want == "cuda"
        moved = pipeline.to(torch.device("cuda" if use_cuda else "cpu"))
        pipe = moved if moved is not None else pipeline  # some versions move in place
        if config.DIARIZEN_BATCH > 0:                     # per-stream VRAM lever — accuracy-neutral
            pipe.embedding_batch_size = config.DIARIZEN_BATCH
            pipe.segmentation_batch_size = config.DIARIZEN_BATCH
        return pipe

    def _get_embedder(self):
        """Lazy-load the CAM++ embedder for the ephemeral linker (no main.py/factory dependency)."""
        if self._embedder is _UNSET:
            self._embedder = self._load_embedder()
        return self._embedder

    @staticmethod
    def _load_embedder():
        try:
            from .embed.onnx_embedder import OnnxSpeakerEmbedder

            if config.ID_EMBEDDER_PATH.exists():
                return OnnxSpeakerEmbedder(config.ID_EMBEDDER_PATH).load()
        except Exception:  # noqa: BLE001 — degrade to no-linking rather than hard-fail finish()
            pass
        return None

    # ── StreamingDiarizer contract ─────────────────────────────

    def start(self, workspace_id: str) -> None:
        self._workspace_id = workspace_id
        self._buf = []
        self._n_samples = 0
        self._started = True

    def feed(self, chunk: np.ndarray, sample_rate: int = 16_000) -> list[Segment]:
        if not self._started:
            raise RuntimeError("feed() before start()")
        if sample_rate != self._sample_rate:
            raise ValueError(f"expected {self._sample_rate} Hz, got {sample_rate}")
        block = np.asarray(chunk, dtype=np.float32).ravel()
        self._n_samples += block.size
        # The RAM-guard reject only applies to the one-pass path. When windowing is enabled (explicit
        # DIARIZE_CHUNK_SEC, or auto-chunk armed for over-cap clips), peak memory is bounded to one
        # window, so a long clip is safe — don't reject it; finish() will window it.
        if (
            self._max_samples is not None
            and self._n_samples > self._max_samples
            and not config.DIARIZE_CHUNK_SEC
            and not config.DIARIZE_AUTOCHUNK_SEC
        ):
            cap_sec = self._max_samples / self._sample_rate
            raise ClipTooLongError(
                f"clip exceeds DIARIZEN_MAX_CLIP_SEC ({cap_sec:.0f}s): "
                f"{self._n_samples / self._sample_rate:.0f}s and counting"
            )
        self._buf.append(block)
        return []  # batch engine — no incremental output

    def finish(self) -> list[Segment]:
        if not self._started:
            return []
        self._started = False
        if not self._buf:
            return []
        audio = np.concatenate(self._buf)
        self._buf = []                       # free the clip buffer
        chunk_sec = config.DIARIZE_CHUNK_SEC
        if (
            not chunk_sec
            and config.DIARIZE_AUTOCHUNK_SEC
            and (audio.size / self._sample_rate) > config.DIARIZEN_MAX_CLIP_SEC
        ):
            chunk_sec = config.DIARIZE_AUTOCHUNK_SEC   # long-meeting safety: window instead of OOM/refuse
        chunk_samples = int(chunk_sec * self._sample_rate) if chunk_sec else 0
        if not chunk_samples or audio.size <= chunk_samples:
            return self._diarize_clip(audio)          # unchanged single-pass path
        return self._diarize_windowed(audio, chunk_samples)

    # ── diarization passes ─────────────────────────────────────

    def _diarize_clip(self, audio: np.ndarray) -> list[Segment]:
        """Decode one (whole-clip or single-window) buffer → sorted local-label segments."""
        if self._pipeline is None:               # lazy load right before use (D1)
            self._pipeline = self._load()
        path = self._write_wav(audio)
        try:
            annotation = self._pipeline(path)
        finally:
            os.unlink(path)
        segs = [
            Segment(float(seg.start), float(seg.end), str(label))
            for seg, _, label in annotation.itertracks(yield_label=True)
        ]
        segs.sort(key=lambda s: (s.start, s.local_speaker))
        return segs

    def _diarize_windowed(self, audio: np.ndarray, chunk_samples: int) -> list[Segment]:
        """Decode the clip window-by-window (bounded memory), stitching speakers with the linker."""
        sr = self._sample_rate
        linker = _EphemeralSpeakerLinker(self._get_embedder(), config.DIARIZE_LINK_THRESH)
        out: list[Segment] = []
        for w_start, w_end in _window_bounds(audio.size, chunk_samples):
            window = audio[w_start:w_end]
            win_start_sec = w_start / sr
            segs = self._diarize_clip(window)        # window-relative times, window-local labels
            # group this window's spans by local label, then resolve each to a global id once
            by_label: dict[str, list[Segment]] = {}
            for s in segs:
                by_label.setdefault(s.local_speaker, []).append(s)
            label_map = {
                label: linker.assign(self._collect_span_audio(window, spans, sr), sr)
                for label, spans in by_label.items()
            }
            for s in segs:                           # relabel + shift to absolute timestamps
                out.append(Segment(win_start_sec + s.start, win_start_sec + s.end,
                                    label_map[s.local_speaker]))
        out.sort(key=lambda s: (s.start, s.local_speaker))
        return out

    # ── helpers ────────────────────────────────────────────────

    @staticmethod
    def _collect_span_audio(window: np.ndarray, spans: list[Segment], sr: int) -> np.ndarray:
        """Concatenate one local speaker's audio spans within a window (for embedding)."""
        parts = []
        for s in spans:
            a = max(0, int(s.start * sr))
            b = min(window.size, int(s.end * sr))
            if b > a:
                parts.append(window[a:b])
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)

    def _write_wav(self, audio: np.ndarray) -> str:
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        pcm16 = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self._sample_rate)
            w.writeframes(pcm16.tobytes())
        return path
