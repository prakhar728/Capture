#!/usr/bin/env python3
"""Attach to the running Electron app over the Chrome DevTools Protocol and watch the in-person recording
WebSocket from the CLIENT side: readyState + bufferedAmount + the close code.

This is the tool that produced the definitive finding:
    held 174s -> readyState=3, close code=1006, clean=false, bufferedAmount=0 the ENTIRE time
i.e. zero backpressure (app + server both healthy) yet the TCP was killed by the gateway. Not our code.

`bufferedAmount` is the tell: if it CLIMBS -> the server stopped reading (backpressure); if it stays ~0 ->
neither side is stalling and the drop is pure transport (the gateway).

Setup — launch the app WITH the debug port first (the double-npm swallows the flag, so run electron directly):
    cd <repo>/conclave-shape-rotator/external/shape-rotator-os/apps/os
    CONCLAVE_API_BASE=https://<app-id>-8000.dstack-pha-prod5.phala.network \
    CONCLAVE_CAPTURE_WS_BASE=wss://<app-id>-8087.dstack-pha-prod5.phala.network \
    CONCLAVE_CAPTURE_TOKEN=<token> SRWK_DEVTOOLS=1 \
      ../../node_modules/.bin/electron . --remote-debugging-port=9222
then:  python3 cdp-ws-monitor.py     (then Connect + Record in the app)
Needs: pip install websockets
"""
import asyncio, json, sys, time, urllib.request, websockets

CDP_HTTP = "http://localhost:9222/json"

# Patch window.WebSocket so we can grab the in-person socket instance + its close event.
HOOK = (r"""(function(){var O=window.__origWS||window.WebSocket;window.__origWS=O;window.__lastWS=null;"""
        r"""window.__wsClose=null;function W(u,p){var ws=p===undefined?new O(u):new O(u,p);"""
        r"""if(String(u).indexOf('inperson')>-1){window.__lastWS=ws;ws.addEventListener('close',"""
        r"""function(e){window.__wsClose={code:e.code,clean:e.wasClean,reason:e.reason};});}return ws;}"""
        r"""W.prototype=O.prototype;['CONNECTING','OPEN','CLOSING','CLOSED'].forEach("""
        r"""function(k){W[k]=O[k];});window.WebSocket=W;return 'ok';})()""")
POLL = ("(function(){var w=window.__lastWS;if(!w)return 'none';"
        "return JSON.stringify({rs:w.readyState,buf:w.bufferedAmount,close:window.__wsClose});})()")


def find_page():
    ts = json.load(urllib.request.urlopen(CDP_HTTP, timeout=8))
    for t in ts:
        if t.get("type") == "page" and "devtools" not in t.get("url", ""):
            return t["webSocketDebuggerUrl"]
    raise SystemExit("no app page on :9222 — launch the app with --remote-debugging-port=9222 first")


async def main():
    page = find_page()
    print("page:", page)
    async with websockets.connect(page, max_size=None) as ws:
        counter = 0

        async def ev(method, params=None):
            nonlocal counter
            counter += 1
            mid = counter
            await ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
            while True:
                r = json.loads(await ws.recv())
                if r.get("id") == mid:
                    return r.get("result", {})

        await ev("Runtime.enable")
        await ev("Runtime.evaluate", {"expression": HOOK})
        print("HOOK INSTALLED — Connect + Record now. polling readyState/bufferedAmount…")
        start = time.time()
        while time.time() - start < 600:
            res = await ev("Runtime.evaluate", {"expression": POLL, "returnByValue": True})
            val = res.get("result", {}).get("value", "?")
            el = time.time() - start
            if val == "none":
                await asyncio.sleep(2)
                continue
            d = json.loads(val)
            print(f"[+{el:.0f}s] readyState={d['rs']} bufferedAmount={d['buf']} close={d['close']}")
            if d["close"] is not None:
                print(f"=== CLOSED: code={d['close']['code']} clean={d['close']['clean']} "
                      f"bufferedAmount-at-close={d['buf']} ===")
                break
            await asyncio.sleep(3)


asyncio.run(main())
