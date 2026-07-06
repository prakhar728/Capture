#!/usr/bin/env python3
"""Bare WS client: stream silence to the in-person diart endpoint and report how long the socket holds.

Proves whether the Phala gateway kills a CLEAN long-lived WebSocket. When we ran it against the prod CVM it
HELD 240s with no drop — while real recordings die at 70-174s — which is how we knew the drop isn't a fixed
gateway limit but flaky long-lived-WS behavior, and isn't our app (this probe has no app, no rendering).

Usage:  python3 ws-hold-probe.py <conclave-app-id> <capture-token> [seconds=240] [workspace=probe]
Needs:  pip install websockets
"""
import asyncio, sys, time, websockets

APP = sys.argv[1]
TOK = sys.argv[2]
SECS = int(sys.argv[3]) if len(sys.argv) > 3 else 240
WS = sys.argv[4] if len(sys.argv) > 4 else "probe"
URL = (f"wss://{APP}-8087.dstack-pha-prod5.phala.network/v1/inperson/stream"
       f"?uid=probe-hold-{int(time.time())}&workspace={WS}&token={TOK}&store_audio=false")
SILENCE = b"\x00\x00" * 8000  # 0.5s of int16 silence @ 16 kHz


async def main():
    start = time.time()
    try:
        async with websockets.connect(URL, max_size=None, open_timeout=30, ping_interval=None) as ws:
            async def drain():
                try:
                    while True:
                        await ws.recv()
                except Exception:
                    pass
            asyncio.create_task(drain())
            while time.time() - start < SECS:
                await ws.send(SILENCE)
                await asyncio.sleep(0.5)
            print(f"HELD {time.time()-start:.0f}s — NO drop (a clean WS survived this long)")
    except Exception as e:  # noqa: BLE001
        print(f"DROPPED after {time.time()-start:.0f}s: {type(e).__name__}: {str(e)[:100]}")


asyncio.run(main())
