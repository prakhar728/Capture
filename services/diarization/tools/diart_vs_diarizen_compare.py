"""EVAL — compare diart (live engine) vs DiariZen (post engine) on the same clip.

The handoff exists because diart (fast, live) is less accurate than DiariZen (the authoritative post
pass). This quantifies the gap on one clip: speaker count, segment count, speech per speaker, and —
if an AMI-style gold RTTM is given (`--rttm`) — the diarization error rate (DER) for each.

diart runs LOCALLY (.venv-diart). DiariZen is acquired one of three ways:
  • `--diarizen-rttm FILE` / `--diarizen-json FILE` — segments you exported from a box run (tested path)
  • `--ssh`                                        — a one-off call to the GPU box (best-effort; needs
                                                     the box reachable + a GPU claim — see --help)
  • (nothing)                                      — diart-only summary

The box call honors `gpu take`/`release` and NEVER uses `--force`.

    # local diart only:
    .venv-diart/bin/python tools/diart_vs_diarizen_compare.py
    # full compare from an exported DiariZen RTTM + gold:
    .venv-diart/bin/python tools/diart_vs_diarizen_compare.py --diarizen-rttm dz.rttm --rttm gold.rttm
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]   # services/diarization (the package root)
sys.path.insert(0, str(ROOT))
SR = 16_000
FIX = ROOT / "tests" / "fixtures" / "speakers"

# How to reach the DiariZen GPU box (override via flags). See memory: diarizen-gpu-box.
BOX_HOST = "shaperotator@fractal.ln.soc1024.com"
BOX_PROXY = "/usr/bin/nc -X connect -x %h:443 %h %p"


def _clip(wav: Path | None) -> np.ndarray:
    if wav:
        a, sr = sf.read(str(wav), dtype="float32")
        assert sr == SR, f"{wav}: {sr} != {SR} Hz"
        return a if a.ndim == 1 else a.mean(axis=1)
    parts = []
    for name in ["spkA_1", "spkB_1", "spkA_2", "spkB_1", "spkA_1", "spkB_1"]:
        a, sr = sf.read(FIX / f"{name}.wav", dtype="float32")
        parts.append(a if a.ndim == 1 else a.mean(axis=1))
    return np.concatenate(parts)


def run_diart(audio: np.ndarray) -> list[tuple[float, float, str]]:
    """Raw diart diarization (no identity) — feed the whole clip, collect (start, end, speaker)."""
    from diarization.diart_engine import DiartDiarizer
    d = DiartDiarizer(offline=True)
    d.start("compare")
    segs, step = [], int(0.5 * SR)
    for i in range(0, len(audio), step):
        segs += list(d.feed(audio[i:i + step], SR))
    segs += list(d.finish())
    return [(s.start, s.end, s.local_speaker) for s in segs]


def diarizen_via_ssh(audio: np.ndarray, host: str, proxy: str) -> list[tuple[float, float, str]]:
    """One-off DiariZen call on the GPU box: take the GPU, run the box engine on the clip, release.

    Best-effort — assumes the box exposes `~/diarizen/run_segments.py <wav>` printing JSON
    [[start,end,speaker],...]. Adjust BOX_* / the remote command for your box layout.
    """
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        sf.write(tf.name, np.clip(audio, -1, 1), SR, subtype="PCM_16")
        local_wav = tf.name
    ssh = ["ssh", "-o", f"ProxyCommand={proxy}", host]
    remote = ("gpu take 'diart-vs-diarizen compare' && "
              "~/diarizen/.venv/bin/python ~/diarizen/run_segments.py /tmp/_cmp.wav; "
              "rc=$?; gpu release; exit $rc")
    subprocess.run([*ssh, "true"], check=True, timeout=60)                       # connectivity probe
    subprocess.run(["scp", "-o", f"ProxyCommand={proxy}", local_wav, f"{host}:/tmp/_cmp.wav"],
                   check=True, timeout=120)
    out = subprocess.run([*ssh, remote], check=True, timeout=900, capture_output=True, text=True)
    rows = json.loads(out.stdout.strip().splitlines()[-1])
    return [(float(a), float(b), str(c)) for a, b, c in rows]


def load_rttm(path: Path) -> list[tuple[float, float, str]]:
    segs = []
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if f and f[0] == "SPEAKER":
            start, dur = float(f[3]), float(f[4])
            segs.append((start, start + dur, f[7]))
    return segs


def summarize(name: str, segs: list[tuple[float, float, str]]) -> None:
    spk = sorted({s for _, _, s in segs})
    per = {k: round(sum(e - s for s, e, sp in segs if sp == k), 1) for k in spk}
    total = sum(e - s for s, e, _ in segs)
    print(f"  {name:10} speakers={len(spk):<2} segments={len(segs):<3} speech={total:6.1f}s  per-speaker={per}")


def der(ref: list[tuple[float, float, str]], hyp: list[tuple[float, float, str]]) -> float | None:
    try:
        from pyannote.core import Annotation, Segment as PSeg
        from pyannote.metrics.diarization import DiarizationErrorRate
    except ImportError:
        print("  (DER skipped — pip install pyannote.metrics)")
        return None
    def ann(rows):
        a = Annotation(uri="clip")
        for st, en, sp in rows:
            a[PSeg(st, en)] = sp
        return a
    return float(DiarizationErrorRate()(ann(ref), ann(hyp)))


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare diart vs DiariZen diarization on a clip.")
    ap.add_argument("--wav", type=Path, default=None, help="clip (default: in-repo fixture clip)")
    ap.add_argument("--rttm", type=Path, default=None, help="gold RTTM → report DER for each engine")
    ap.add_argument("--diarizen-rttm", type=Path, default=None, help="DiariZen segments as RTTM")
    ap.add_argument("--diarizen-json", type=Path, default=None, help="DiariZen segments as [[s,e,spk],…] JSON")
    ap.add_argument("--ssh", action="store_true", help="fetch DiariZen via a one-off GPU-box call")
    ap.add_argument("--host", default=BOX_HOST)
    ap.add_argument("--proxy", default=BOX_PROXY)
    a = ap.parse_args()

    audio = _clip(a.wav)
    print(f"clip: {len(audio)/SR:.1f}s\n")
    diart = run_diart(audio)
    summarize("diart", diart)

    diarizen = None
    if a.diarizen_rttm:
        diarizen = load_rttm(a.diarizen_rttm)
    elif a.diarizen_json:
        diarizen = [(float(s), float(e), str(k)) for s, e, k in json.loads(a.diarizen_json.read_text())]
    elif a.ssh:
        try:
            diarizen = diarizen_via_ssh(audio, a.host, a.proxy)
        except Exception as exc:  # noqa: BLE001
            print(f"  diarizen   (box call failed: {exc})")
    if diarizen is not None:
        summarize("diarizen", diarizen)

    gold = load_rttm(a.rttm) if a.rttm else None
    if gold is not None:
        summarize("gold", gold)
        print()
        d = der(gold, diart)
        if d is not None:
            print(f"  DER diart    = {d:.3f}")
        if diarizen is not None:
            dz = der(gold, diarizen)
            if dz is not None:
                print(f"  DER diarizen = {dz:.3f}")

    if diarizen is None:
        print("\n  DiariZen not provided — pass --diarizen-rttm/--diarizen-json (from a box run), "
              "or --ssh to call the GPU box.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
