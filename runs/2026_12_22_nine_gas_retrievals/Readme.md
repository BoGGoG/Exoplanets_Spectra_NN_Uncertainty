# Set D: PLATON retrievals of 100 test planets on four binnings (slice 018, step 8)
Decided by Marco (2026-12-22). **Run 2026-12-22/23** (status: slice log and `docs/handoff/018.md`): D_ariel, D_nirspec_prism, D_soss_g395h_lrs with `queue.sh`
(five slots); **D_random_snapped needs one slot** with `XLA_PYTHON_CLIENT_ALLOCATOR=platform` (five slots crashed the PC through GPU memory, see RUNBOOK):
copy `queue.sh`, set `SLOTS=1`, the set list to `D_random_snapped`, add the allocator to the `export` line, timeout 24h (used: `out/queue_random_1slot.sh`).
- Data: `runs/2026_12_22_nine_gas_test_sets/out/D_*` (`make_d.py` there): planets 0-99 of the test set, full resolution, the bins, sigma and noise draw of
  `C_ariel` (52 bins), `C_nirspec_prism` (184), `C_soss_g395h_lrs` (752) and `A_random_snapped` (training-like random layouts, 1-999 bins, 148 on average). **30 ppm** only.
- `run.py`: dynesty as in step 9 (`runs/2026_12_21_nine_gas_retrieval_timing/`): settings of PLATON's `run_dynesty` (bound "multi"), **250 live points, one sampler
  seed** (generator (0, planet)); all 13 parameters free with the database prior; unbound planets rejected; forward model of the database
  (`platon_sim/forward.py`, unbinned, binned in the likelihood with `retrieval.bin_gather`; checked against the D file's `y_clean`, < 0.01 sigma).
- Output per planet `out/<set>/planet<i>_live250_seed0.npz`: weighted samples, ln Z ± error, quantile of the truth per parameter, S/N and `visible` (S/N > 10, the
  step 9 rule: these planets are reported separately as well), y, sigma, bins, time, likelihood count, commit.
- `queue.sh <worktree>`: the four sets one after the other, five processes side by side (slot k = planets k, k + 5, ...), started 10 s apart; a slot without
  `DONE` is restarted once (finished planets are skipped), 12 h timeout per process. Run a copy, from a detached worktree of the commit (RUNBOOK).
- **Cost (estimate from step 9):** ≈ 10-15 min per planet with five side by side → ≈ 4-5 h per set, **≈ 17-20 h of GPU** for all four. PRISM and the combined
  set are more informative than Ariel (more likelihoods expected); set A has 0.2-29 µm ranges (up to 100k wavelengths, slower per likelihood).
- Smoke test (CPU, 30 live points, 150 likelihoods, planets 0 and 1 of D_soss_g395h_lrs and D_random_snapped): runs, files complete, bins agree with the file to 0.0002 sigma.
