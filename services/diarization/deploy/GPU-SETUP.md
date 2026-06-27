# Bring up a fresh GPU box for DiariZen — copy-paste runbook

> Stand up the **DiariZen post engine** (the authoritative GPU diarizer) on **any** fresh CUDA box and
> wire it to the local Conclave stack via an SSH tunnel. This captures every gotcha hit on 2026-06-26
> (io.net Tesla T4, Ubuntu 22.04, Python 3.10) so the next box is ~5 commands, no debugging.
>
> The box is **stateless** (no voiceprints — identity is VFTE's job), so it's disposable: swap GPUs by
> re-running this + repointing one var. DiariZen weights are **CC-BY-NC → eval-only**.

## Variables
```bash
BOX=ionet@<NEW_IP>          # the fresh GPU box (port 22)
LOCAL=/Users/prakharojha/Desktop/me/personal/shape-rotator-all/capture-acoustic-diarization/services/diarization
```

## 0. SSH access (do this once per box)
io.net reuses IPs, so an old host key for the same IP triggers `REMOTE HOST IDENTIFICATION HAS CHANGED`,
and a fresh VM won't trust your key yet.
```bash
ssh-keygen -R <NEW_IP>                                   # clear any stale host key for this IP
cat ~/.ssh/id_ed25519.pub                                # → add this line to the box's ~/.ssh/authorized_keys
ssh -o StrictHostKeyChecking=accept-new $BOX 'hostname && nvidia-smi --query-gpu=name --format=csv,noheader'
```
If `Permission denied (publickey)`: the box hasn't trusted your key — add the pubkey (above) to the box's
`~/.ssh/authorized_keys` via the provider console, then retry.

## 1. Copy the service to the box
```bash
rsync -az --delete --exclude '.venv*' --exclude '__pycache__' --exclude '.git' --exclude 'build/' \
  -e "ssh -o StrictHostKeyChecking=accept-new" "$LOCAL/" $BOX:~/diarization/
```
Fixtures (`tests/fixtures/speakers/*.wav`) and `models/campplus.onnx` come along — both are needed.

## 2. Set up + warm (one script, ~3–6 min)
```bash
ssh $BOX 'cd ~/diarization && bash deploy/setup_gpu_box.sh'
```
This is `deploy/setup_gpu_box.sh` — it: installs `python3-venv`+`ffmpeg`, builds `.venv-diarizen`
(torch 2.1.1+cu121 + pyannote), installs DiariZen from source, installs the **extras `--no-deps` skips**
(`semver omegaconf rich tensorboardX` — the import dies on missing `semver` without these), re-pins
`numpy==1.26.4`, installs the FastAPI runtime stack, and warms the model cache. Ends with `MODEL_CACHED_OK`.

## 3. Start the service
```bash
ssh $BOX 'cd ~/diarization && nohup bash deploy/run_gpu_service.sh > ~/service.log 2>&1 & sleep 6 && curl -sf localhost:8086/health'
# → {"status":"ok","engine":"diarizen","version":"0.1.0"}
```

## 4. Tunnel from your Mac + smoke-test
```bash
cd /Users/prakharojha/Desktop/me/personal/shape-rotator-all
DIARIZE_BOX=$BOX bash scripts/diarize-tunnel.sh up          # localhost:8086 → box DiariZen
# smoke (2-speaker fixture):
curl -s -X POST http://localhost:8086/diarize -H "Authorization: Bearer dev-diarize-token" \
  -F file=@/tmp/2spk.wav -F workspace=ws1 | tail -1
```
Conclave already points at the tunnel (`CONCLAVE_DIARIZE_URL=http://host.docker.internal:8086` in
`docker-compose.migrated.yml`). **Swapping GPUs = re-run steps 0–4 with the new IP; nothing in the
app/compose changes.** Tear down: `bash scripts/diarize-tunnel.sh down`.

---

## Gotchas (all hit on 2026-06-26 — the scripts above already handle them)
| Symptom | Cause | Fix (baked into setup_gpu_box.sh) |
|---|---|---|
| `ensurepip is not available` on `python3 -m venv` | box ships without `python3-venv` | `apt install python3-venv` (step 1) |
| `ModuleNotFoundError: No module named 'semver'` on engine import | DiariZen installed `--no-deps` skips its runtime deps | `pip install semver omegaconf rich tensorboardX` (step 5) |
| `cannot import name 'DiariZenPipeline' from 'diarizen'` | misleading — it's the `semver` failure surfacing via the import fallback | same as above |
| prefetch script errors / demands a token | `scripts/prefetch_diarizen_model.py` is **stale** (old `fpm.` layout, wrong gating check) | don't use it — setup warms via `diarization.diarizen_engine` directly; model is **public, no token** |
| `REMOTE HOST IDENTIFICATION HAS CHANGED` | io.net reused the IP for a new VM | `ssh-keygen -R <IP>` (step 0) |
| `Permission denied (publickey)` | fresh VM doesn't trust your key | add `~/.ssh/id_ed25519.pub` to the box's `authorized_keys` (step 0) |
| numpy 2.x errors at runtime | a transitive dep bumps numpy | re-pin `numpy==1.26.4` (step 5) |

## Footprint (Tesla T4, batch=1) — for sizing
~885 MB VRAM (flat across clip length), 2.6–3 GB RAM, RTF ~0.13–0.18. DiariZen worker ≈ 2 GB VRAM +
4–8 GB RAM. Long clips auto-chunk past `CAPTURE_DIARIZEN_MAX_CLIP_SEC` to bound RAM.
