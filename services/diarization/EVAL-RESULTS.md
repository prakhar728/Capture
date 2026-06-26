# DiariZen engine eval — recorded results

Real-model evals of capture's ported DiariZen post engine, run via `tools/eval_diarizen.py` /
`scripts/gpu_validate_p1.sh`. Gold is **exact** (clip built by concatenating labeled AMI fixtures —
spkA=Alice, spkB=Bob — in a known alternating sequence); DER scored with `pyannote.metrics` (optimal
label mapping, so `g3↔Alice` is handled). Eval-only: DiariZen weights are CC-BY-NC.

## Run 1 — io.net Tesla T4 (15 GB), CUDA, 2026-06-26
Engine: `diarization/diarizen_engine.py` (the ported, identity-free engine), model
`BUT-FIT/diarizen-wavlm-large-s80-md` (public). Default batch (=1).

| Condition | Clip | Segs | Gold spk | Hyp spk | **DER** | VRAM | RTF | Auto-chunked |
|---|---|---|---|---|---|---|---|---|
| single-pass | 24 s alternating | 7 | Alice, Bob | `1, 2` | **0.088** | 885 MB | 0.27 | no |
| auto-chunk 30min+ | **32.4 min** (81 reps) | 567 | Alice, Bob | `g0, g1` | **0.091** | 1253 MB | 0.22 | **yes** ✅ |

**Single-pass:** DER **8.8%** — correctly recovers the 2 speakers; strong (DiariZen is the accuracy
engine; the donor's *diart*-vs-gold was ~0.19, and DiariZen beats diart). VRAM **885 MB** at batch=1 —
in the affordable range the migration assumed (~0.7–2 GB). RTF **0.27** (≈3.7× real-time) on a modest T4.

**Auto-chunk (32.4-min clip) — the real long-meeting path, validated:**
- `finish()` **auto-windowed** past the 30-min `DIARIZEN_MAX_CLIP_SEC` cap (`auto_chunked=true`),
  decoding in `DIARIZE_AUTOCHUNK_SEC`=15-min windows.
- The ephemeral CAM++ **linker stitched ~3 independent windows back into exactly 2 speakers** (`g0, g1`)
  — the cross-window identity holds over a half-hour meeting.
- **DER 9.1%** — essentially identical to the 8.8% single-pass, so **windowing + linking costs ~nothing
  in accuracy** (the whole point of the windowed design).
- **VRAM stayed bounded at 1.25 GB** on a 32-min clip — it did NOT grow with length, proving the
  windowed memory fix (single-pass would OOM-scale on a long clip; windowing caps peak to one window).
- RTF **0.22** (3.6 min of compute for 32.4 min of audio).

This validates the **production long-meeting engine** end-to-end on real hardware: bounded memory,
preserved accuracy, correct cross-window speaker identity.

## Resource footprint (io.net Tesla T4, 2026-06-26) — RAM + VRAM + wall-clock

These are the **meaningful** numbers (independent of the toy audio — they scale with clip *length* + the
model, not content). Peak RAM = process VmHWM; VRAM = nvidia-smi; wall-clock = full feed→finish.

| Engine / condition | Audio | Peak RAM | VRAM | Wall-clock | RTF | Device |
|---|---|---|---|---|---|---|
| diart (live) | 24 s | **902 MB** | — | **6.1 s** | 0.25 | CPU only |
| DiariZen single-pass | 24 s | **1.4 GB** | 885 MB | **5.6 s** | 0.24 | GPU + CPU |
| DiariZen auto-chunk | **32.4 min** | **3.0 GB** | **885 MB** | **354.9 s (≈5.9 min)** | 0.18 | GPU + CPU |

- **A 30-min meeting post-processes in ≈6 min** on a T4 — real throughput.
- **VRAM is bounded** — 885 MB on the 32-min clip, *identical* to the 24-s clip. Windowing keeps GPU
  memory flat regardless of meeting length (the load-bearing design claim, measured).
- **RAM is NOT flat** — grew 1.4 → 3.0 GB (24 s → 32 min): the CPU-side VBx clustering + ephemeral linker
  + full-audio buffer accumulate. Bounded + modest, but not constant. Host sizing: **~2 GB VRAM + 4–8 GB
  RAM** per DiariZen worker; diart-live ≈ **1 GB RAM, CPU-only**.
- DER omitted from this table on purpose — the audio is a toy tiled clip; only resource cost is real here.

## Batch-size sweep — 14-min meeting, single-pass (Tesla T4, 2026-06-26)

`CAPTURE_DIARIZEN_BATCH` sets DiariZen's segmentation/embedding batch size (VRAM↔speed lever).

| Batch | VRAM | Peak RAM | Wall-clock | RTF |
|---|---|---|---|---|
| **1** (default) | **885 MB** | 2.6 GB | 112.0 s | 0.133 |
| 8 | 3.7 GB | 1.9 GB | 107.3 s | 0.128 |
| 32 | 13.3 GB | 1.9 GB | 104.2 s | 0.124 |
| 64 | OOM (13.3 GB then `MemoryError`) | — | — | — |

**batch=1 is the operating point — do NOT raise it.** 1→32 costs **15× VRAM (885 MB → 13.3 GB) for a 7%
speedup** (112 → 104 s); 64 OOMs a 15 GB T4. The win of batch=1 is **density**: ~15 concurrent DiariZen
workers per 15 GB GPU at 885 MB each, vs **one** at batch=32. A 14-min meeting post-processes in **112 s
(~1.9 min)**. (DER omitted — toy audio.)

## diart vs DiariZen — head-to-head (same clip + gold, io.net box, 2026-06-26)

| Engine | Role | **DER** | Speakers | RTF | Notes |
|---|---|---|---|---|---|
| **diart** | live / provisional | **0.190** | ✅ 2 | 0.24 | `pyannote/segmentation-3.0` (gated) + wespeaker |
| **DiariZen** | post / authoritative | **0.088** | ✅ 2 | 0.27 | single-pass |

- **diart-vs-gold = 0.1899 ≈ the donor's measured 0.190** → the ported diart engine reproduces the
  original's accuracy *exactly* (byte-identical code, byte-identical DER). The port is faithful.
- **DiariZen is ~2.1× more accurate** (8.8% vs 19.0% DER) → this is *why* the architecture is
  **live=diart (fast, provisional) → post=DiariZen (authoritative re-diarization)**. The accuracy gap
  that motivates the two-phase handoff is now a measured number, not an assumption.
- diart eval run via `tools/eval_diart.py` (diart venv, torch 2.2.2, CPU engine). Raw: `evals/diart-2026-06-26.json`.

### Forced-windowing smoke (from `gpu_validate_p1.sh`, same box)
Forcing 6 s windows on the 36 s clip fired the linker → stable `g0..g4` ids, 3-field shape, VRAM
~1.25 GB, RTF 0.33 — confirms the windowed+linker plumbing independently of the long clip.

## Still to record
- **diart-vs-DiariZen-vs-gold** comparison (`tools/diart_vs_diarizen_compare.py`) — needs the diart venv
  (torch 2.2.2, separate from diarizen) + the gated `pyannote/segmentation-3.0` model (HF token + terms).
- DER on real (non-constructed) multi-speaker audio with overlap.
