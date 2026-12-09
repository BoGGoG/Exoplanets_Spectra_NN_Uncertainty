# Slice 011, step 3: Deep Sets model L on the ballpark generator

Reading rules: `docs/slices/011-realistic-generator.md` ("Reading rules for step 3"), fixed with Marco before the runs.
Code: `source_jax/atmo/train.py` (training), `source_jax/atmo/evaluate.py` (test sets A, ariel, merged, C, C2, S; CPU).
Config: `config.toml` (model L settings; the script forces d_out = 6, relative depths, the Ariel range 0.5–7.8 µm).

Runs (outputs gitignored):
- `out_g_s0`, `out_g_s1`: general model, random layouts R ∈ [0.5, 100] (seeds 0, 1)
- `out_sp_s0`: specialist, trained on the Ariel 52 bins only (`train.layout_set = "ariel"`)

```bash
cp runs/2026_12_09_atmo_deepsets/run_batch.sh /tmp/atmo_run_batch.sh   # bash reads a script while it runs: run a copy
nohup bash /tmp/atmo_run_batch.sh "$PWD" runs/2026_12_09_atmo_deepsets step3 \
  "g_s0|--set train.seed=0" "g_s1|--set train.seed=1" "sp_s0|--set train.layout_set=\"ariel\"" > /dev/null 2>&1 &
```
First look (Marco, 2026-12-09): the same three with `--set train.steps=150000 --set train.eval_every=5000`, tag `first`, outputs
`out_first_g_s0`, `out_first_g_s1`, `out_first_sp_s0`. Then the 1M runs (tag `step3`) as above.
`run_batch.sh` trains from a code snapshot (`out_code_<tag>`: `source_jax` + HEAD + uncommitted diff), starts every run with `--resume`
(restarts continue from `out_*/ckpt`), then evaluates each on the CPU. Progress: `batch_<tag>.log`, `out_<name>.log`, `out_<name>/history.jsonl`.

Results: (filled in after the runs)
