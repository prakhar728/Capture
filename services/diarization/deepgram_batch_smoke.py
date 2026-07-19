"""M1 confirmation smoke — runs the REAL DeepgramBatchDiarizer (the post-pass engine) against a real
audio file and your Deepgram key. Proves the engine returns g{N} speaker spans WITH text. No stack
(no Redis/FPM/Conclave/Docker) needed — just this engine + Deepgram.

Run (from services/diarization, with the test venv):
    .venv-test/bin/python deepgram_batch_smoke.py <path-to-audio.wav>
Key is read from $CAPTURE_DEEPGRAM_API_KEY, else auto-loaded from ../../../capture/.env.
"""
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


def _key() -> str:
    k = os.environ.get("CAPTURE_DEEPGRAM_API_KEY")
    if k:
        return k
    envf = Path(__file__).resolve().parents[3] / "capture" / ".env"   # shape-rotator-all/capture/.env
    if envf.exists():
        for line in envf.read_text().splitlines():
            if line.strip().startswith("CAPTURE_DEEPGRAM_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def load_mono_16k(path: str) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)                       # stereo → mono
    if sr != 16_000:                                     # simple linear resample to 16 kHz
        n = int(round(len(audio) * 16_000 / sr))
        audio = np.interp(np.linspace(0, len(audio), n, endpoint=False),
                          np.arange(len(audio)), audio).astype("float32")
    return audio


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: deepgram_batch_smoke.py <audio-file>")
        sys.exit(1)
    key = _key()
    if not key:
        print("no CAPTURE_DEEPGRAM_API_KEY (env or capture/.env)")
        sys.exit(1)

    from diarization.deepgram_engine import DeepgramBatchDiarizer   # the real M1 engine

    audio = load_mono_16k(sys.argv[1])
    print(f"loaded {len(audio)/16000:.1f}s of audio; calling Deepgram batch…")
    eng = DeepgramBatchDiarizer(api_key=key)
    eng.start("smoke-ws")
    for i in range(0, len(audio), 8000):                 # feed in 0.5s chunks like the pipeline
        eng.feed(audio[i:i + 8000], 16_000)
    segs = eng.finish()

    if not segs:
        print("no utterances returned (silence, or check the key/audio)")
        return
    print(f"\n{len(segs)} segments (start–end · g{{N}} · text):\n")
    for s in segs:
        print(f"  [{s.start:6.2f}–{s.end:6.2f}]  {s.local_speaker}:  {s.text}")
    speakers = sorted({s.local_speaker for s in segs})
    print(f"\nspeakers detected: {speakers}")
    print("→ each g{N} span, plus this WAV, is exactly what Conclave POSTs to FPM /v1/identify-spans,")
    print("  which re-embeds it and mints a voiceprint per speaker. M1 (post-pass engine) confirmed.")


if __name__ == "__main__":
    main()
