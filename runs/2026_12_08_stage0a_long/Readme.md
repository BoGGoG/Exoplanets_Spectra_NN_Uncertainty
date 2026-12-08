# Slice 009 step 0: the Stage 0a model trained longer and on finer bins

The model of slice 007 (2b / D1; Deep Sets, 24 fixed token features, φ 128-128-128→64, ρ 256×3, full-covariance Gaussian, ensemble of 5) on the
exact linear toy, with the settings agreed with Marco on 2026-12-08 (`docs/slices/009-stage0a-followup.md`, step 0):
- training layouts R ∈ [0.5, 300] (2b / D1: [0.5, 100]); at most 884 bins over the full range;
- 1,000,000 steps (D1: 270k), batch 128 (128M simulated spectra), cosine lr 1e-3 → 1e-5, seed 0;
- new training options (`source_jax/binning/train0a.py`): per-member gradient clipping at norm 100 (median norms 5–17 in a 6k-step test,
  spikes 50–550), EMA of the weights (0.9999), validation every 10k steps on 2048 spectra from the training range, the weights with the lowest
  validation KL kept (raw or EMA; `ensemble.eqx` = the selected ones, `meta.json` → `selected`), full-state checkpoints every 10k steps (resume
  is bit-for-bit).

Run (GPU, from the repo root; the runner snapshots `source_jax/` into `out/code` and resumes after a crash or stall):
```bash
cp runs/2026_12_08_stage0a_long/run.sh /tmp/run009.sh && nohup bash /tmp/run009.sh "$PWD" > /dev/null 2>&1 &
JAX_PLATFORMS=cpu $JPY -m source_jax.binning.eval0a --out runs/2026_12_08_stage0a_long/out     # test sets A–E, C2, S
```
Outputs (`out/`, gitignored): `ensemble.eqx`, `ensemble_last.eqx`, `best_{raw,ema}.eqx`, `meta.json`, `history.jsonl`, `train.log`, `runner.log`,
`sysmon.csv`, `ckpt/`, `code/`, `eval/`. Notebook: `notebooks/slice_009_stage0a_long.py`.

**Result (2026-12-08):** done at 15:07 (3.8 h); selected EMA weights of step 990k. Close to exact inside the training range (A KL 0.009, widths +1.5 %;
C KL 0.021, +4 %); 0a pass rule missed by σ_r on B fine (+6.1 %, limit 5 %); bin-number scan: within 1.5 % up to 300 bins, +9 % at 1200, breaks beyond.
Loss spikes in single members from step 130k (clipped). Details: `docs/RESULTS.md` 2026-12-08 (slice 009).
