# GPU box runbook — RTX 3090 @ fractal (Task #16 job-queue WORKER)

> Stand up the **DiariZen queue worker** (Task #16) on the **shared RTX 3090** box
> `fractal.ln.soc1024.com`, and verify it on the GPU. This box is different from the io.net T4 in
> `GPU-SETUP.md` in two ways that matter, so it gets its own doc:
>
> 1. **Access is via an HTTP-CONNECT proxy on :443** (no direct port-22 SSH), the card is **shared**
>    (cooperative `gpu take`/`release`, **no root/sudo/docker**), and DiariZen is **already installed**
>    here in `~/diarizen/.venv` (torch 2.1.1+cu121, CUDA on the 3090).
> 2. We run the **queue worker**, not the old blocking `/diarize` web service. The worker **reaches OUT**
>    to Conclave (pulls jobs from Redis, GETs audio, POSTs the result) — so the network plumbing is a
>    **reverse** tunnel (box → your Mac), the opposite of the old forward tunnel (Mac → box:8086).
>
> DiariZen weights are **CC-BY-NC → eval-only**. The box is stateless (no voiceprints — identity is
> VFTE's job in Conclave); jobs live in Conclave's Redis, so a worker/box restart loses nothing.

---

## 0. Box facts (✅ confirmed 2026-06-29)
| | |
|---|---|
| Host | `amiller-fractal` · NVIDIA **RTX 3090 (24 GB)**, driver 580, CUDA-capable |
| SSH | `shaperotator@fractal.ln.soc1024.com` **through an HTTP-CONNECT proxy on :443** |
| Etiquette | shared card, `llamaops` group, **no root** · `gpu take`/`gpu release` (one heavy job at a time) |
| Engine | **already installed**: `~/diarizen/.venv` → torch 2.1.1+cu121, `cuda True`, `import diarizen` OK |
| Weights | DiariZen model **pre-cached** (the old service ran with `HF_HUB_OFFLINE=1`) |
| Missing | **`redis`** python lib (one `pip install`); no redis-server on the box (Redis lives on your Mac) |
| Old code | `~/diarizen/app` = the **old blocking `/diarize` service** (FPM-era). Leave it as a fallback; remove only after the worker is green (§7). |

### SSH access (note the `nc` path gotcha)
The proxy needs `nc` at its **real macOS path** — `/usr/bin/nc`, NOT `/bin/nc` (the latter doesn't exist
on macOS and fails with `no such file or directory`).
```bash
ssh -o CheckHostIP=no -o ProxyCommand='/usr/bin/nc -X connect -x %h:443 %h %p' \
    shaperotator@fractal.ln.soc1024.com
```
Set `PROXY="-o CheckHostIP=no -o ProxyCommand='/usr/bin/nc -X connect -x %h:443 %h %p'"` to reuse below.

---

## 1. Ship the worker code to the box  ▶ to-run
Only code moves (~few hundred KB). The `.venv`, caches, and weights stay on the box.
```bash
LOCAL=/Users/prakharojha/Desktop/me/personal/shape-rotator-all/capture-jobs-queue/services/diarization
rsync -az \
  --exclude '.venv*' --exclude '__pycache__' --exclude '.pytest_cache' --exclude '.git' \
  -e "ssh -o CheckHostIP=no -o ProxyCommand='/usr/bin/nc -X connect -x %h:443 %h %p'" \
  "$LOCAL/" shaperotator@fractal.ln.soc1024.com:~/capture-diarization/
```
This lands `worker.py`, the `diarization/` package (incl. `jobqueue.py`), and `tests/fixtures/speakers/*.wav`.
> **Linker model note:** there's no `models/campplus.onnx` in this tree. The CAM++ cross-window linker is
> only used when a clip is **chunked** (> `CAPTURE_DIARIZEN_MAX_CLIP_SEC`, default 30 min). Short smoke
> clips and normal meetings run unchunked, so it's not needed for the steps here. For very long clips,
> copy a `campplus.onnx` into `~/capture-diarization/models/` first.

## 2. Add `redis` to the existing engine venv  ▶ to-run
Reuse the box's working DiariZen venv — just add the queue client (and `fakeredis` for the offline smoke).
```bash
ssh $PROXY shaperotator@fractal.ln.soc1024.com \
  '~/diarizen/.venv/bin/pip install -q redis fakeredis && \
   ~/diarizen/.venv/bin/python -c "import redis, fakeredis, diarizen, torch; print(\"deps OK\", torch.cuda.is_available())"'
```

---

## 3. ⚠️ THE TEST STEPS — what's different from the old GPU setup
The old box (`GPU-SETUP.md`) was verified by a **forward tunnel + `curl POST /diarize`**: Conclave (or you)
pushed a recording to the box and read speakers back. **There is no such endpoint here** — the worker is
driven by the queue. So verification is two new steps:

### 3a. Worker GPU smoke — no network, no Conclave, no tunnels  ▶ to-run  *(do this first)*
Runs a fixture clip through the **real `worker.process_job`** + **real DiariZen on the 3090**, with the
audio-fetch and result-callback stubbed. Proves the exact GPU-dependent half the unit tests mock.
```bash
ssh $PROXY shaperotator@fractal.ln.soc1024.com bash -lc '
  gpu take "task16 diarize worker smoke"
  cd ~/capture-diarization
  CAPTURE_DIARIZER=diarizen CAPTURE_DIARIZEN_DEVICE=auto HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  ~/diarizen/.venv/bin/python - <<"PY"
import json, uuid, fakeredis
import worker
from diarization import jobqueue
from diarization.factory import build_diarizer

r = fakeredis.FakeStrictRedis(decode_responses=True)
jobqueue.ensure_group(r)
job_id = uuid.uuid4().hex
payload = {"session_id":"s1","meeting_id":"m1","workspace":"ws1",
           "audio_ref":"stub","callback_url":"stub","authoritative":"1"}
pj = json.dumps(payload)
r.hset(f"jobs:{job_id}", mapping={"job_id":job_id,"type":"diarize","status":"queued","attempts":"0","payload":pj})
r.xadd(jobqueue.config.DIARIZE_JOBS_STREAM, {"job_id":job_id,"type":"diarize","payload":pj})

msg_id, fields = jobqueue.read_new(r, count=8)[0]
posted = {}
res = worker.process_job(
    fields, client=r, msg_id=msg_id,
    diarizer=build_diarizer(),                                   # ← REAL DiariZen on the GPU
    fetch=lambda ref: open("tests/fixtures/speakers/spkA_1.wav","rb").read(),
    post=lambda url, jid, segs, auth: posted.update(segments=segs, authoritative=auth),
)
print("result      :", res)                                     # expect: done
print("job status  :", r.hget(f"jobs:{job_id}","status"))       # expect: done
print("pending     :", r.xpending(jobqueue.config.DIARIZE_JOBS_STREAM, jobqueue.config.DIARIZE_JOBS_GROUP)["pending"])  # 0 → acked
print("authoritative:", posted.get("authoritative"))            # expect: True
print("segments    :", posted.get("segments"))                  # [{start,end,local_speaker}, ...] — identity-free
PY
  gpu release
'
```
**PASS** = `result: done`, `job status: done`, `pending: 0`, and a non-empty `segments` list of
`{start,end,local_speaker}` dicts (no `voiceprint_id`/`name` — identity is VFTE's job, not the worker's).

### 3b. Full end-to-end with Conclave — reverse tunnels  ▶ to-run  *(after 3a + your local stack is up)*
The worker on the box must reach **your Mac's** Redis + Conclave. Open a session with **reverse forwards**
so `localhost` on the box points back at your Mac:
```bash
# from your Mac — confirm your local stack's published ports first (Redis + Conclave API):
ssh -o CheckHostIP=no -o ProxyCommand='/usr/bin/nc -X connect -x %h:443 %h %p' \
    -R 6379:localhost:6379 \
    -R 8080:localhost:<CONCLAVE_API_PORT> \
    shaperotator@fractal.ln.soc1024.com
```
On your Mac's Conclave (local stack env), set the queue on + point the job's URLs at the reverse tunnel
(the worker resolves these as `localhost` on the box → back to your Mac):
```bash
CONCLAVE_DIARIZE_JOBS=queue
CONCLAVE_INPERSON_VIA_CAPTURE=1
REDIS_URL=redis://localhost:6379/0
CONCLAVE_AUDIO_FETCH_URL=http://localhost:8080/api/diarize/audio
CONCLAVE_DIARIZE_RESULT_CALLBACK_URL=http://localhost:8080/api/diarize/result
# optional shared secrets (set the matching CAPTURE_* on the worker):
CONCLAVE_AUDIO_FETCH_TOKEN=<svc-token>   CONCLAVE_DIARIZE_RESULT_TOKEN=<svc-token>
```
Run the worker (inside the reverse-tunnel session, on the box):
```bash
cd ~/capture-diarization
CAPTURE_DIARIZER=diarizen CAPTURE_DIARIZEN_DEVICE=auto HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
REDIS_URL=redis://localhost:6379/0 \
CAPTURE_AUDIO_FETCH_TOKEN=<svc-token>  CAPTURE_DIARIZE_RESULT_TOKEN=<svc-token> \
~/diarizen/.venv/bin/python worker.py        # gpu take/release around long runs
```
Then **record a meeting** (or upload audio) in Conclave and watch:
```bash
redis-cli XLEN diarize_jobs                   # a job was enqueued by finalize
redis-cli HGETALL jobs:<id>                   # status queued → processing → done
redis-cli XLEN diarize_jobs:dead              # should stay 0
# in Conclave: the meeting's resolved_speakers gets voiceprint_ids → names after the callback
```
**PASS** = the job reaches `done`, nothing in `diarize_jobs:dead`, and the meeting's `resolved_speakers`
is populated (identity reconciled by `POST /api/diarize/result`).

---

## 4. Durability spot-check (optional)  ▶ to-run
Kill the worker mid-job (Ctrl-C) after a job is claimed but before it finishes → restart `worker.py`.
The job is still in Redis (`HGETALL jobs:<id>` = `processing`), gets **reclaimed** (`XAUTOCLAIM`) on the
next poll, and completes. No job lost. (This is exactly what `tests/test_worker.py` proves with fakes.)

## 5. Sizing (RTX 3090, batch=1)
DiariZen ≈ 0.7–2 GB VRAM (flat across clip length), RTF ~0.07–0.18 on this card → a 30-min meeting in a
few minutes. ~15 workers would fit in 24 GB, but the card is **shared** — run one at a time and `release`.

## 6. Teardown
```bash
# stop the worker (Ctrl-C in its session), then on the Mac:
# close the reverse-tunnel SSH session.
ssh $PROXY shaperotator@fractal.ln.soc1024.com 'gpu status'    # confirm released
```

## 7. Remove the OLD service — only after the worker is green
Once §3a/§3b pass, the old blocking service in `~/diarizen/app` is superseded and can go. **Keep the
engine venv + weights** (`~/diarizen/.venv`, the HF cache) — the worker reuses them.
```bash
ssh $PROXY shaperotator@fractal.ln.soc1024.com 'ls ~/diarizen/app && mv ~/diarizen/app ~/diarizen/app.OLD.$(date +%F)'
# verify the worker still runs from ~/capture-diarization, THEN: rm -rf ~/diarizen/app.OLD.*
```

---

## Old box (io.net T4) vs this box (fractal RTX 3090) — at a glance
| | `GPU-SETUP.md` (io.net T4) | **this doc** (fractal RTX 3090) |
|---|---|---|
| Access | direct `ionet@<IP>` SSH :22 | proxy: `shaperotator@fractal…` via HTTP-CONNECT :443 (`/usr/bin/nc`) |
| Card | dedicated T4 | **shared** 3090, `gpu take`/`release`, no root |
| Engine install | `setup_gpu_box.sh` builds `.venv-diarizen` from scratch | **already installed** in `~/diarizen/.venv` (reuse + add `redis`) |
| What runs | blocking **`/diarize` web service** (uvicorn :8086) | **queue worker** (`worker.py`, pulls `diarize_jobs`) |
| Network | **forward** tunnel Mac→box:8086; Conclave POSTs in | **reverse** tunnel box→Mac; worker pulls Redis + POSTs callback out |
| Verify | `curl POST /diarize` with a fixture | **§3a worker smoke** (no net) + **§3b record→job→callback reconcile** |
