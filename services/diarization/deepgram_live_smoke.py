"""M2 confirmation smoke — streams a WAV through the REAL live engine (DeepgramLiveDiarizer +
DeepgramTranscriber sharing one DeepgramSession, exactly as the in-person service wires them) against
real Deepgram streaming. Prints live speaker-labelled segments WITH text as they finalize, then the
tail at finish. No mic / no stack needed — proves the live path end-to-end against Deepgram.

Run (from services/diarization, with the test venv):
    .venv-test/bin/python deepgram_live_smoke.py <path-to-audio.wav>
Key from $CAPTURE_DEEPGRAM_API_KEY, else ../../../capture/.env (same as the batch smoke).
"""
import os
import sys
import time

import numpy as np

from deepgram_batch_smoke import _key, load_mono_16k   # reuse the loaders


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: deepgram_live_smoke.py <audio-file>")
        sys.exit(1)
    key = _key()
    if not key:
        print("no CAPTURE_DEEPGRAM_API_KEY (env or capture/.env)")
        sys.exit(1)
    os.environ["CAPTURE_DEEPGRAM_API_KEY"] = key   # so config picks it up for span-builder tuning

    from diarization.deepgram_engine import DeepgramLiveDiarizer, DeepgramSession, DeepgramTranscriber

    audio = load_mono_16k(sys.argv[1])
    session = DeepgramSession(api_key=key)
    diar = DeepgramLiveDiarizer(session=session)      # diarizer face
    tr = DeepgramTranscriber(session)                 # transcriber face — SAME session (like the service)
    print(f"streaming {len(audio)/16000:.1f}s to Deepgram live…\n")
    diar.start("smoke")

    def emit(seg, kind):
        text = tr.transcribe(np.zeros(0, np.float32), 16_000, span=seg)   # text from the shared buffer
        print(f"  {kind} [{seg.start:6.2f}–{seg.end:6.2f}]  {seg.local_speaker}:  {text}")

    step = 8000                                        # 0.5s chunks, like the browser recorder
    for i in range(0, len(audio), step):
        for seg in diar.feed(audio[i:i + step]):
            emit(seg, "live ")
        time.sleep(0.05)                               # let the receiver interleave (loosely real-time)
    for seg in diar.finish():
        emit(seg, "final")

    print("\n→ live spans stream in as speakers finish talking; text comes from the SAME Deepgram")
    print("  stream (no second ASR). This is the in-person live path. M2 confirmed.")


if __name__ == "__main__":
    main()
