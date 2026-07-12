# Diarization policies (Track 0 policy-injection layer)

A **policy is a named env-file**, not a code change. Each file here is **one policy = one experiment
cell**: a set of `CAPTURE_*` / `OMP_NUM_THREADS` knob values that hold the pipeline constant while we
sweep the diart/DiariZen tuning surface (Commits 1–2) and measure the result on the cockpit.

## Contract
- **`CAPTURE_POLICY`** names the file to source (`policies/<name>.env`); default `prod`.
- **`CAPTURE_RUN_ID`** stamps the individual run (defaults to the policy name). Both are stamped onto
  every emitted metric's `dims` (`{"policy":…, "run":…}`) so a curve is attributable to its cell.
- **Real env vars still win** — the launcher `source`s the file with `set -a` so exported values fill
  in *unset* knobs, but anything already exported (the sealed deploy env) overrides the file.
- **`prod.env` ≡ today's validated operating point.** Never change a validated default here; add new
  `test-*.env` cells to explore.

## Launcher
```bash
# run the RTF bench under the step-1.0 sweep cell
CAPTURE_POLICY=test-diart-step1 ./run_policy.sh python bench_rtf.py 60 "$CAPTURE_DIART_STEP"
# run the service under prod (default)
./run_policy.sh uvicorn service:app --port 8086
```
`run_policy.sh` sources `policies/${CAPTURE_POLICY:-prod}.env`, exports `CAPTURE_POLICY` +
`CAPTURE_RUN_ID`, then `exec`s the given command.

## DIART-SWEEP grid (`test-diart-<step>-<omp>-<batch>.env`)
The RTF<1 search cells (`task-plan/p0-diarization/DIART-SWEEP.md`). Sweep the diart perf levers on the
4-vCPU CVM and let the data pick — do **not** assume any single cell wins. Driven by `tools/sweep_diart.py`.
- **step × OMP** (batch=1) are diart's real perf levers: `0.5/1.0/1.5/2.0` × `2/3/4`.
  `0.5-2-1` = the prod baseline (threads backwards on a 4-vCPU box); `1.0-4-1` = the old fix-plan candidate.
- **batch** (`1.0-4-{2,4}`) is a DiariZen/perf knob — diart is `buffer_with_count=1`, so expect ~no RTF
  effect; the cells characterize that rather than assume it.
- Every cell holds `step ≤ latency ≤ 5.0` (diart's constraint). The winner = lowest RTF **with headroom**
  (≤ ~0.7) that **holds DER** — then stage-on-win.

## Stage on win
When a sweep cell wins, **copy its winning values into the sealed deploy env**
(`environments/deploy-tonight.env`) — this matches the existing sealed-env deploy model. **Never point
prod at a `test-*` file**; the test cells are experiment scratch, not a deploy source.
