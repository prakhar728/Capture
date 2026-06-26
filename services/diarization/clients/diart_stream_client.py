"""WebSocket streaming client for /v1/diarize/stream — end-to-end live diarization (run in .venv-diart).

Streams a wav to the live diarize WebSocket at WALL-CLOCK PACE (int16 PCM, mono 16 kHz, 0.5 s frames)
and prints each segment the server emits, live. Pairs with a running FPM core (FPM_DIARIZER=diart).
Defaults to the in-repo fixture clip so it's self-contained.

    # terminal 1 — the eval live app (diart engine, temp data dir, a dev token):
    CAPTURE_DIARIZER=diart CAPTURE_DIARIZE_TOKEN=e2e \\
      .venv-diart/bin/uvicorn service:app --port 8099
    # terminal 2 — the client:
    .venv-diart/bin/python clients/diart_stream_client.py --token e2e
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import websockets

ROOT = Path(__file__).resolve().parents[1]   # services/diarization
SR = 16_000
FEED_SEC = 0.5
FIX = ROOT / "tests" / "fixtures" / "speakers"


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


async def run(url: str, token: str, workspace: str, tag: str, wav: Path | None) -> int:
    audio = _clip(wav)
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
    uri = f"{url}/v1/diarize/stream?workspace={workspace}&tag={tag}"
    print(f"connecting {uri}  ({len(audio)/SR:.1f}s clip · {FEED_SEC}s frames · live pace · tag={tag})\n")
    n = 0
    async with websockets.connect(uri, additional_headers={"Authorization": f"Bearer {token}"}) as ws:
        async def sender():
            step = int(FEED_SEC * SR) * 2          # bytes/frame (int16)
            t0 = time.monotonic()
            for k, i in enumerate(range(0, len(pcm), step)):
                await ws.send(pcm[i:i + step])
                await asyncio.sleep(max(0.0, t0 + (k + 1) * FEED_SEC - time.monotonic()))  # pace
            await ws.send(b"")                     # meeting-end sentinel

        async def receiver():
            nonlocal n
            t0 = time.monotonic()
            async for msg in ws:
                m = json.loads(msg)
                if m.get("type") == "transcript":
                    print(f"\n[transcript] {len(m['segments'])} segments — meeting ended")
                    break
                n += 1
                print(f"  [t+{time.monotonic()-t0:5.1f}s] {m['start']:6.2f}-{m['end']:6.2f}  "
                      f"{m['local_speaker']:>9}")

        await asyncio.gather(sender(), receiver())
    print(f"\n{n} live segments received end-to-end over the WebSocket.  "
          f"{'PASS ✅' if n > 0 else 'FAIL ❌'}")
    return 0 if n > 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8099")
    ap.add_argument("--token", required=True)
    ap.add_argument("--workspace", default="ws1")
    ap.add_argument("--tag", default="live")
    ap.add_argument("--wav", type=Path, default=None)
    a = ap.parse_args()
    return asyncio.run(run(a.url, a.token, a.workspace, a.tag, a.wav))


if __name__ == "__main__":
    raise SystemExit(main())
