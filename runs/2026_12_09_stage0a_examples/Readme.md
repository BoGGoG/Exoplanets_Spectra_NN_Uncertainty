# Stage 0a: 50 example spectra per test set (slice 010)

Inference only (no training): every evaluated Stage 0a run of slices 007 / 009 (15 runs) predicts the first 50 spectra of the test sets
A, B fine and B coarse with its selected weights (`ensemble.eqx`), for section 1 of `notebooks/slice_010_stage0a_eval.py` (Marco,
2026-12-09: "store more than 8 example spectra (30-50)"). `eval0a` stores only 8. The test sets are regenerated exactly as in `eval0a`
(same seeds and call order); the script checks that the first 8 reproduce the stored `ex_*` arrays (θ equal, ensemble mean within 1e-3 exact sd).

```bash
JAX_PLATFORMS=cpu PYTHONPATH=. $JPY runs/2026_12_09_stage0a_examples/examples.py --n 50 <run out dirs...>
```
Run 2026-12-09 on the CPU (≈ 2 min for 15 runs); all 15 matched. Output (gitignored): `out/<run dir, / → __>.npz`, keys `ex_<set>__<field>`
as in `eval/arrays.npz`, plus `exposure`.
