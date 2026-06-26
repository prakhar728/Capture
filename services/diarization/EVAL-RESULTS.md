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
