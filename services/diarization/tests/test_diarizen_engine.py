"""Branch A / step 1 — DiariZenDiarizer conforms to the C1 StreamingDiarizer seam.

These run in the torch-free CORE venv: the engine module imports only numpy + base, and
the heavy torch/diarizen stack is loaded lazily inside finish() (decision D1), so contract
conformance, the batch feed() shape, the guards, and the lazy seam are all testable without
the diarizen venv. The real diarize (model load + decode) is exercised by the gated e2e test
(tests/test_diarize_diarizen_api.py).
"""
import os
import sys

import numpy as np
import pytest

from diarization.base import Segment, StreamingDiarizer
from diarization.diarizen_engine import ClipTooLongError, DiariZenDiarizer

SR = 16_000


def _chunk(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SR), dtype=np.float32)


def test_is_a_streaming_diarizer():
    assert isinstance(DiariZenDiarizer(), StreamingDiarizer)


def test_exposes_contract_methods():
    d = DiariZenDiarizer()
    assert callable(d.start) and callable(d.feed) and callable(d.finish)


def test_feed_is_batch_no_incremental_output():
    d = DiariZenDiarizer()
    d.start("ws1")
    # batch engine: every feed() returns [] — segments only come at finish() (C1 allows empty)
    assert d.feed(_chunk(0.5), SR) == []
    assert d.feed(_chunk(2.0), SR) == []


def test_feed_before_start_raises():
    with pytest.raises(RuntimeError):
        DiariZenDiarizer().feed(_chunk(1.0), SR)


def test_feed_wrong_sample_rate_raises():
    d = DiariZenDiarizer()
    d.start("ws1")
    with pytest.raises(ValueError):
        d.feed(_chunk(1.0), 8_000)


def test_start_resets_buffer():
    d = DiariZenDiarizer()
    d.start("ws1")
    d.feed(_chunk(1.0), SR)
    d.start("ws2")          # new session drops the prior buffer
    assert d._buf == []


def test_finish_without_audio_is_empty():
    d = DiariZenDiarizer()
    d.start("ws1")
    assert d.finish() == []          # no audio fed → nothing to diarize, no model load
    assert "diarizen" not in sys.modules


def test_buffered_batch_capability_flag():
    # Hint the identify layer reads via getattr(diarizer, "buffered_batch", False): this engine
    # emits all segments at finish(), so the trailing-audio buffer must retain the whole clip.
    assert DiariZenDiarizer().buffered_batch is True


def test_lazy_seam_no_heavy_import_until_finish():
    # Constructing + feeding must not import torch/diarizen (D1: load only in finish()).
    # Asserted as "feed() imports no NEW torch/diarizen" rather than "torch globally absent", so the
    # check holds even when another engine's test (diart) has already pulled torch into the process
    # (the donor kept these in separate venvs; capture's single-venv CI runs them together).
    torch_before = "torch" in sys.modules
    dz_before = "diarizen" in sys.modules
    d = DiariZenDiarizer()
    d.start("ws1")
    d.feed(_chunk(1.0), SR)
    assert ("diarizen" in sys.modules) == dz_before
    assert ("torch" in sys.modules) == torch_before


def test_segments_carry_no_identity_type():
    # Separation shape + the optional post-pass `text` (None for DiariZen). Never any identity field.
    s = Segment(0.0, 1.0, "speaker0")
    assert {f for f in s.__dataclass_fields__} == {"start", "end", "local_speaker", "text"}
    assert s.text is None   # DiariZen is separation-only; text stays None
    for forbidden in ("voiceprint", "name", "embedding", "confidence", "decision"):
        assert forbidden not in s.__dataclass_fields__


# ── step 4: clip-length cap (RAM guard) ─────────────────────────────


@pytest.fixture
def _no_windowing(monkeypatch):
    # The RAM-guard reject is the SINGLE-PASS guard; windowing supersedes it (long clips are
    # bounded to one window, so they're never rejected). Disable BOTH explicit windowing and the
    # long-meeting auto-chunk fallback to exercise the legacy hard-refuse cap path.
    from diarization import config
    monkeypatch.setattr(config, "DIARIZE_CHUNK_SEC", 0)
    monkeypatch.setattr(config, "DIARIZE_AUTOCHUNK_SEC", 0)


def test_cap_rejects_oversized_clip_before_model_load(_no_windowing):
    # DiariZen loads the whole clip in RAM; oversize audio must be rejected in feed() before
    # any model load — proves the cap is a pre-load guard (D1+D4), testable without diarizen.
    d = DiariZenDiarizer(max_clip_sec=0.5)
    d.start("ws1")
    with pytest.raises(ClipTooLongError):
        d.feed(_chunk(1.0), SR)          # 1.0 s > 0.5 s cap
    assert "diarizen" not in sys.modules


def test_cap_accumulates_across_feeds(_no_windowing):
    d = DiariZenDiarizer(max_clip_sec=1.0)
    d.start("ws1")
    assert d.feed(_chunk(0.5), SR) == []   # 0.5 s — under cap
    with pytest.raises(ClipTooLongError):
        d.feed(_chunk(0.6), SR)            # cumulative 1.1 s > 1.0 s cap


def test_under_cap_does_not_raise():
    d = DiariZenDiarizer(max_clip_sec=10.0)
    d.start("ws1")
    assert d.feed(_chunk(2.0), SR) == []


def test_cap_zero_disables_guard():
    # 0 / None disables the cap (unbounded) — feeding a long clip must not raise.
    d = DiariZenDiarizer(max_clip_sec=0)
    d.start("ws1")
    assert d.feed(_chunk(30.0), SR) == []


def test_cap_defaults_from_config(monkeypatch, _no_windowing):
    from diarization import config
    monkeypatch.setattr(config, "DIARIZEN_MAX_CLIP_SEC", 1.0)
    d = DiariZenDiarizer()                  # no explicit cap → uses config default
    d.start("ws1")
    with pytest.raises(ClipTooLongError):
        d.feed(_chunk(1.5), SR)


def test_cap_not_enforced_when_windowing_enabled(monkeypatch):
    # With windowing on (default), a clip past the cap is NOT rejected — windowing makes it safe.
    from diarization import config
    monkeypatch.setattr(config, "DIARIZE_CHUNK_SEC", 90)
    d = DiariZenDiarizer(max_clip_sec=0.5)
    d.start("ws1")
    assert d.feed(_chunk(2.0), SR) == []     # 2.0 s > 0.5 s cap, but windowing → no reject
    assert "diarizen" not in sys.modules


# ── windowed diarization (long-meeting RAM/VRAM fix) ────────────────

from diarization.diarizen_engine import _EphemeralSpeakerLinker, _window_bounds  # noqa: E402


def test_window_bounds_single_when_fits():
    # clip <= one window, or chunk disabled → one (0, n) window = unchanged single-pass path
    assert _window_bounds(100, 200) == [(0, 100)]
    assert _window_bounds(100, 0) == [(0, 100)]
    assert _window_bounds(0, 50) == [(0, 0)]


def test_window_bounds_tail_and_exact():
    assert _window_bounds(250, 100) == [(0, 100), (100, 200), (200, 250)]   # short tail window
    assert _window_bounds(200, 100) == [(0, 100), (100, 200)]               # exact multiple


def test_config_windowing_defaults():
    from diarization import config
    assert config.DIARIZE_CHUNK_SEC == 0.0          # prod: unchunked default (auto-chunk handles long)
    assert config.DIARIZE_LINK_THRESH == config.MATCH_ACCEPT
    assert config.DIARIZEN_DEVICE == "auto"


def test_config_prod_defaults():
    # the production operating point baked into the defaults
    from diarization import config
    assert config.DIARIZEN_BATCH == 1               # minimal per-stream VRAM
    assert config.DIARIZE_CHUNK_SEC == 0.0          # unchunked normal meetings
    assert config.DIARIZE_AUTOCHUNK_SEC == 900.0    # 15-min auto-chunk beyond the cap
    assert config.DIARIZEN_MAX_CLIP_SEC == 1800.0   # 30-min chunk-ON threshold
    assert config.DIARIZEN_DEVICE == "auto"


class _FakeEmbedder:
    """Deterministic embedder: maps an audio's constant amplitude to a one-hot unit vector,
    so 'same speaker' (same amplitude) → identical vector, different speakers → orthogonal."""

    def extract(self, audio, sample_rate):
        if audio.size < sample_rate:        # < 1 s → too short, like the real embedder
            return None
        code = int(round(float(np.mean(audio)) / 0.1))   # 0.1→1, 0.2→2, ...
        v = np.zeros(8, dtype=np.float32)
        v[code % 8] = 1.0
        return v


def _spk_audio(code: int, seconds: float = 2.0) -> np.ndarray:
    return np.full(int(seconds * SR), 0.1 * code, dtype=np.float32)


def test_linker_same_voice_same_id_diff_voice_new_id():
    lk = _EphemeralSpeakerLinker(_FakeEmbedder(), threshold=0.45)
    a1 = lk.assign(_spk_audio(1), SR)
    b = lk.assign(_spk_audio(2), SR)
    a2 = lk.assign(_spk_audio(1), SR)       # same voice as a1
    assert a1 == "g0" and b == "g1"
    assert a2 == a1                          # stitched back to the same global id


def test_linker_short_audio_gets_unique_label():
    lk = _EphemeralSpeakerLinker(_FakeEmbedder(), threshold=0.45)
    g = lk.assign(np.full(int(0.5 * SR), 0.1, dtype=np.float32), SR)   # < 1 s → no embedding
    assert g == "g0"                          # still gets a (unique, never-matched) id
    # a real, embeddable speaker after it still mints a fresh id (the short one never matches)
    assert lk.assign(_spk_audio(1), SR) == "g1"


def test_linker_no_embedder_degrades_to_unique_ids():
    lk = _EphemeralSpeakerLinker(None, threshold=0.45)
    assert lk.assign(_spk_audio(1), SR) == "g0"
    assert lk.assign(_spk_audio(1), SR) == "g1"   # no embedder → cannot stitch, each is fresh


# ── windowed finish() with a mocked DiariZen pipeline ───────────────


class _FakeSeg:
    def __init__(self, start, end):
        self.start = start
        self.end = end


class _FakeAnnotation:
    def __init__(self, tracks):
        self._tracks = tracks                 # list of (FakeSeg, _, label)

    def itertracks(self, yield_label=True):
        yield from self._tracks


class _FakePipeline:
    """Returns one full-window 'speaker0' segment per call; counts calls (= windows decoded)."""

    def __init__(self, window_sec=2.0):
        self.calls = 0
        self._w = window_sec

    def __call__(self, path):
        self.calls += 1
        return _FakeAnnotation([(_FakeSeg(0.0, self._w), None, "speaker0")])


def _windowed_diarizer(monkeypatch, chunk_sec):
    from diarization import config
    monkeypatch.setattr(config, "DIARIZE_CHUNK_SEC", chunk_sec)
    d = DiariZenDiarizer(embedder=_FakeEmbedder())
    d._pipeline = _FakePipeline(window_sec=2.0)   # pre-set → no model load, no torch import
    return d


def test_finish_windows_clip_and_calls_pipeline_per_window(monkeypatch):
    # 3 windows of 2 s; speakers A, B, A. Each window decodes independently (bounded memory) and
    # the per-window 'speaker0' labels are stitched into stable global ids by the linker.
    torch_before = "torch" in sys.modules
    dz_before = "diarizen" in sys.modules
    d = _windowed_diarizer(monkeypatch, chunk_sec=2.0)
    d.start("ws1")
    for code in (1, 2, 1):                    # window 0=A, 1=B, 2=A
        d.feed(_spk_audio(code), SR)
    segs = d.finish()

    assert d._pipeline.calls == 3             # decoded once PER WINDOW (peak memory ~one window)
    # absolute timestamps, monotonic, offset by window start
    assert [(round(s.start, 2), round(s.end, 2)) for s in segs] == [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0)]
    labels = [s.local_speaker for s in segs]
    assert labels[0] == labels[2]             # A in window 0 and 2 → same global id
    assert labels[1] != labels[0]             # B distinct
    # the windowed path uses a fake pipeline → it must import no NEW torch/diarizen (held even if a
    # sibling engine test already loaded torch into the process)
    assert ("torch" in sys.modules) == torch_before and ("diarizen" in sys.modules) == dz_before


def test_finish_short_clip_is_single_pass(monkeypatch):
    # clip shorter than the chunk → single pass (pipeline called once), unchanged behavior
    d = _windowed_diarizer(monkeypatch, chunk_sec=90.0)
    d.start("ws1")
    d.feed(_spk_audio(1, seconds=2.0), SR)
    segs = d.finish()
    assert d._pipeline.calls == 1
    assert [(round(s.start, 2), round(s.end, 2)) for s in segs] == [(0.0, 2.0)]


def test_finish_chunk_zero_disables_windowing(monkeypatch):
    d = _windowed_diarizer(monkeypatch, chunk_sec=0)
    d.start("ws1")
    for code in (1, 2, 1):
        d.feed(_spk_audio(code), SR)
    d.finish()
    assert d._pipeline.calls == 1             # one pass over the whole 6 s clip


# ── real CAM++ embedder on fixtures (gated: needs the ONNX model + onnxruntime) ──


def _read_wav(path):
    import wave
    with wave.open(str(path)) as w:
        raw = w.readframes(w.getnframes())
        sr = w.getframerate()
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0, sr


def _load_real_embedder():
    try:
        from diarization import config
        from diarization.embed.onnx_embedder import OnnxSpeakerEmbedder

        if not config.ID_EMBEDDER_PATH.exists():
            return None
        return OnnxSpeakerEmbedder(config.ID_EMBEDDER_PATH).load()
    except Exception:
        return None


@pytest.mark.skipif(_load_real_embedder() is None,
                    reason="CAM++ ONNX model / onnxruntime not available")
def test_linker_stitches_real_fixtures_with_cam():
    # Real CAM++ embeddings on the in-repo 2-speaker fixtures: A re-identifies across "windows",
    # B stays distinct — the cross-chunk stitch validated end-to-end with the actual model on CPU.
    from pathlib import Path

    fix = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "speakers"
    a1, sr = _read_wav(fix / "spkA_1.wav")
    b1, _ = _read_wav(fix / "spkB_1.wav")
    a2, _ = _read_wav(fix / "spkA_2.wav")

    lk = _EphemeralSpeakerLinker(_load_real_embedder(), threshold=0.45)
    g_a1 = lk.assign(a1, sr)
    g_b = lk.assign(b1, sr)
    g_a2 = lk.assign(a2, sr)

    assert g_a1 != g_b          # different speakers → different global ids
    assert g_a2 == g_a1         # same speaker A across windows → stitched to one id


# ── batch-size knob: _load() caps DiariZen's seg/embed batch from config.DIARIZEN_BATCH ──


class _BatchPipe:
    """Stand-in pipeline: records the batch attrs _load() sets; .to() is a no-op returning self."""

    def __init__(self):
        self.embedding_batch_size = None
        self.segmentation_batch_size = None

    def to(self, _device):
        return self


def _fake_load_stack(monkeypatch, pipe):
    """Inject fake `torch` + `diarizen` modules so _load() runs torch-free on a cpu device."""
    import types

    torch_mod = types.ModuleType("torch")
    torch_mod.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch_mod.device = lambda spec: spec
    monkeypatch.setitem(sys.modules, "torch", torch_mod)

    inference = types.ModuleType("diarizen.pipelines.inference")
    inference.DiariZenPipeline = types.SimpleNamespace(from_pretrained=lambda _name: pipe)
    pipelines = types.ModuleType("diarizen.pipelines")
    pipelines.inference = inference
    diarizen = types.ModuleType("diarizen")
    diarizen.pipelines = pipelines
    monkeypatch.setitem(sys.modules, "diarizen", diarizen)
    monkeypatch.setitem(sys.modules, "diarizen.pipelines", pipelines)
    monkeypatch.setitem(sys.modules, "diarizen.pipelines.inference", inference)


def test_batch_override_sets_pipeline_attrs(monkeypatch):
    from diarization import config

    pipe = _BatchPipe()
    _fake_load_stack(monkeypatch, pipe)
    monkeypatch.setattr(config, "DIARIZEN_DEVICE", "cpu")
    monkeypatch.setattr(config, "DIARIZEN_BATCH", 4)

    loaded = DiariZenDiarizer()._load()
    assert loaded is pipe
    assert pipe.embedding_batch_size == 4
    assert pipe.segmentation_batch_size == 4


def test_batch_zero_leaves_pipeline_default(monkeypatch):
    from diarization import config

    pipe = _BatchPipe()
    _fake_load_stack(monkeypatch, pipe)
    monkeypatch.setattr(config, "DIARIZEN_DEVICE", "cpu")
    monkeypatch.setattr(config, "DIARIZEN_BATCH", 0)

    DiariZenDiarizer()._load()
    assert pipe.embedding_batch_size is None      # untouched → DiariZen's own default
    assert pipe.segmentation_batch_size is None


# ── local-hub load branch: a local model dir constructs the pipeline DIRECTLY ──


class _CtorPipe:
    """Pipeline stand-in that _load() builds via the DIRECT constructor (local-hub branch).

    .to() returns self; batch attrs present so the (batch>0) tail is harmless."""

    def __init__(self):
        self.embedding_batch_size = None
        self.segmentation_batch_size = None

    def to(self, _device):
        return self


class _RecordingPipelineClass:
    """Fake DiariZenPipeline that is BOTH callable as a constructor AND exposes from_pretrained,
    recording which entry point _load() used so the test can assert the local-hub branch."""

    def __init__(self, pipe):
        self._pipe = pipe
        self.ctor_calls = []
        self.from_pretrained_calls = []

    def __call__(self, **kwargs):                 # direct constructor path
        self.ctor_calls.append(kwargs)
        return self._pipe

    def from_pretrained(self, name):              # HF-id path (must NOT be used here)
        self.from_pretrained_calls.append(name)
        return self._pipe


def _fake_localhub_stack(monkeypatch, pipeline_cls):
    """Inject fake torch + diarizen modules whose DiariZenPipeline is `pipeline_cls`."""
    import types

    torch_mod = types.ModuleType("torch")
    torch_mod.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch_mod.device = lambda spec: spec
    monkeypatch.setitem(sys.modules, "torch", torch_mod)

    inference = types.ModuleType("diarizen.pipelines.inference")
    inference.DiariZenPipeline = pipeline_cls
    pipelines = types.ModuleType("diarizen.pipelines")
    pipelines.inference = inference
    diarizen = types.ModuleType("diarizen")
    diarizen.pipelines = pipelines
    monkeypatch.setitem(sys.modules, "diarizen", diarizen)
    monkeypatch.setitem(sys.modules, "diarizen.pipelines", pipelines)
    monkeypatch.setitem(sys.modules, "diarizen.pipelines.inference", inference)


def test_localhub_dir_builds_pipeline_via_constructor(monkeypatch):
    # A local model DIR must construct DiariZenPipeline(diarizen_hub=<Path>, embedding_model=<bin>)
    # directly — NOT via from_pretrained (which would try an HF snapshot_download of the id).
    from pathlib import Path

    from diarization import config

    pipe = _CtorPipe()
    cls = _RecordingPipelineClass(pipe)
    _fake_localhub_stack(monkeypatch, cls)
    monkeypatch.setattr(config, "DIARIZEN_DEVICE", "cpu")
    monkeypatch.setattr(config, "DIARIZEN_BATCH", 0)

    model_dir = "/nonexistent/local/diarizen-hub"          # need not exist on disk
    monkeypatch.setattr(os.path, "isdir", lambda p: p == model_dir)
    wesp = "/home/x/.cache/huggingface/hub/models--pyannote--wespeaker-voxceleb-resnet34-LM/snapshots/abc/pytorch_model.bin"
    import glob as _glob
    monkeypatch.setattr(_glob, "glob", lambda _pat: [wesp])

    loaded = DiariZenDiarizer(model=model_dir)._load()

    assert loaded is pipe
    assert cls.from_pretrained_calls == []                 # local hub → NEVER from_pretrained
    assert len(cls.ctor_calls) == 1                        # built by the direct constructor
    kwargs = cls.ctor_calls[0]
    assert kwargs["diarizen_hub"] == Path(model_dir)       # hub passed as a Path of the model dir
    assert kwargs["embedding_model"] == wesp               # first globbed wespeaker .bin


def test_localhub_missing_wespeaker_raises_and_builds_nothing(monkeypatch):
    # Local hub dir but the wespeaker embedder is NOT cached (empty glob) → RuntimeError,
    # and no pipeline is constructed by either entry point.
    from diarization import config

    pipe = _CtorPipe()
    cls = _RecordingPipelineClass(pipe)
    _fake_localhub_stack(monkeypatch, cls)
    monkeypatch.setattr(config, "DIARIZEN_DEVICE", "cpu")
    monkeypatch.setattr(config, "DIARIZEN_BATCH", 0)

    model_dir = "/nonexistent/local/diarizen-hub"
    monkeypatch.setattr(os.path, "isdir", lambda p: p == model_dir)
    import glob as _glob
    monkeypatch.setattr(_glob, "glob", lambda _pat: [])    # embedder not cached

    with pytest.raises(RuntimeError, match="wespeaker"):
        DiariZenDiarizer(model=model_dir)._load()

    assert cls.ctor_calls == []                            # nothing constructed
    assert cls.from_pretrained_calls == []


# ── long-meeting auto-chunk: an over-cap single-pass clip windows instead of refusing ──


def _autochunk_diarizer(monkeypatch, *, max_sec, chunk_sec, autochunk_sec):
    from diarization import config
    monkeypatch.setattr(config, "DIARIZEN_MAX_CLIP_SEC", max_sec)
    monkeypatch.setattr(config, "DIARIZE_CHUNK_SEC", chunk_sec)
    monkeypatch.setattr(config, "DIARIZE_AUTOCHUNK_SEC", autochunk_sec)
    d = DiariZenDiarizer(embedder=_FakeEmbedder())   # _max_samples = max_sec * SR
    d._pipeline = _FakePipeline(window_sec=2.0)      # pre-set → no model load
    return d


def test_autochunk_windows_overlong_clip(monkeypatch):
    # single-pass default (chunk=0) but clip > cap and autochunk armed → window, don't refuse
    d = _autochunk_diarizer(monkeypatch, max_sec=4.0, chunk_sec=0, autochunk_sec=2.0)
    d.start("ws1")
    d.feed(_chunk(6.0), SR)                       # 6 s > 4 s cap — must NOT raise
    segs = d.finish()
    assert d._pipeline.calls == 3                # auto-windowed at 2 s → 3 windows (bounded memory)
    assert len(segs) == 3


def test_autochunk_disabled_still_refuses(monkeypatch):
    # autochunk off + single-pass + over cap → legacy hard refuse in feed()
    d = _autochunk_diarizer(monkeypatch, max_sec=4.0, chunk_sec=0, autochunk_sec=0)
    d.start("ws1")
    with pytest.raises(ClipTooLongError):
        d.feed(_chunk(6.0), SR)


def test_short_clip_single_pass_with_autochunk_on(monkeypatch):
    # clip UNDER the cap but LONGER than the autochunk window → still single pass. Asymmetric lengths
    # make the `> DIARIZEN_MAX_CLIP_SEC` THRESHOLD load-bearing (not just the window-size guard): the
    # decision to chunk must hinge on crossing the cap, not on the clip merely exceeding the window.
    d = _autochunk_diarizer(monkeypatch, max_sec=10.0, chunk_sec=0, autochunk_sec=2.0)
    d.start("ws1")
    d.feed(_chunk(4.0), SR)                       # 4 s: > 2 s autochunk window, but < 10 s cap
    d.finish()
    assert d._pipeline.calls == 1                # single pass — cap not crossed, so no chunking


# ── _localize_wavlm_src: hub portability (the actual basename-rewrite, was untested) ──────────────
# DiariZen reads <hub>/config.toml and torch.loads model.args.wavlm_src verbatim, so a bare basename
# shipped in the hub MUST be resolved to an absolute hub-local path before load — on ANY machine.

def _write_cfg(hub, wavlm_src_line):
    from pathlib import Path
    Path(hub).mkdir(parents=True, exist_ok=True)
    cfg = Path(hub) / "config.toml"
    cfg.write_text(f'[model.args]\n{wavlm_src_line}\nattention_in = 256\n')
    return cfg


def test_localize_wavlm_src_rewrites_bare_basename_to_hub_local(tmp_path):
    from pathlib import Path
    from diarization.diarizen_engine import _localize_wavlm_src
    hub = tmp_path / "our-hub"
    cfg = _write_cfg(hub, 'wavlm_src = "WavLM-Base+.pt"')     # bare filename as shipped
    _localize_wavlm_src(hub)
    expected = str(hub / "WavLM-Base+.pt")                    # resolved against THIS hub dir
    text = cfg.read_text()
    assert f'wavlm_src = "{expected}"' in text, text          # rewritten to absolute hub-local path
    assert "attention_in = 256" in text                       # rest of the config untouched


def test_localize_wavlm_src_is_idempotent(tmp_path):
    from diarization.diarizen_engine import _localize_wavlm_src
    hub = tmp_path / "our-hub"
    cfg = _write_cfg(hub, 'wavlm_src = "WavLM-Base+.pt"')
    _localize_wavlm_src(hub)                                   # 1st: rewrite to absolute
    after_first = cfg.read_text()
    _localize_wavlm_src(hub)                                   # 2nd: already hub-local → no-op
    assert cfg.read_text() == after_first                     # not rewritten again (read-only-safe)


def test_localize_wavlm_src_noop_when_missing_or_no_key(tmp_path):
    from pathlib import Path
    from diarization.diarizen_engine import _localize_wavlm_src
    hub = tmp_path / "our-hub"
    hub.mkdir()
    _localize_wavlm_src(hub)                                   # no config.toml → no raise, no file
    assert not (hub / "config.toml").exists()
    cfg = hub / "config.toml"
    cfg.write_text('[model.args]\nattention_in = 256\n')       # config without wavlm_src
    _localize_wavlm_src(hub)
    assert cfg.read_text() == '[model.args]\nattention_in = 256\n'   # left untouched
