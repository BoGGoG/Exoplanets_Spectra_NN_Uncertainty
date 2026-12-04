# Handoff (merged): slice 008 (main checkout, branch `slice-008-repulsion-unlabeled`, rebased onto slice 007) and slice 007 (worktree `../Exoplanets_Marco_007`)

_Merged 2026-12-02/03 by the rebase of `slice-008-repulsion-unlabeled` onto `slice-007-binning-plan` (`1db9efb`). One section per slice session; each session edits only its own (CLAUDE.md, "Parallel slices and worktrees"). Slice 008: the worktree table and section 000h (housekeeping, 2026-12-02 evening, written on the 008 branch). Slice 007: sections 00000 (2026-12-02 evening: plan summary, worktree rules), 0000 (2026-12-03: Marco's four points), 000 (network figure); the 007 worktree's own HANDOFF is the one to read for 007. Section 00 and below: the slice 006 review / slice 008 plan session and older handoffs (sections 1–9: slice 006, 2026-11-27; still valid except where marked)._

## Worktrees and branches (2026-12-03 01:00)
| directory | branch | slice | note |
|---|---|---|---|
| `Exoplanets_Marco/` (main checkout) | `slice-008-repulsion-unlabeled` | 008 | not frozen: the night queue runs from `run008` (section 008n); its `out/` is the queue's output |
| `../Exoplanets_Marco_run008` | detached at `0deb99f` | 008 | day queue done 2026-12-03 17:24; can be removed |
| `../Exoplanets_Marco_run008b` | detached at `711d4ea` | 008 | stage `pt` done 2026-12-03 19:08; can be removed |
| `../Exoplanets_Marco_007` | `slice-007-binning-plan` | 007 | plan, summary; `data` is an untracked symlink, never commit it |

History is one line (since the rebase of 2026-12-03): `main` `7f89d1a` ← 006 `db1deae` ← 007 (`bc221ce` … `6105e2b` … `9c8c88b`, `914283a`, `1db9efb`) ← 008 (slice 008 code, slides, handoffs; its copy of the worktree rules was dropped as already in 007). Backup of the pre-rebase 008 tip: branch `backup/slice-008-pre-rebase` (delete once the rebased branch is confirmed). Nothing pushed.

## 008e. Slice 008, session of 2026-12-04: day queues evaluated, results report (nothing running)
**Reminder for Marco: read `docs/notes/slice_008_results.pdf`** (6 pages, interim results of all 20 runs; asked for on 2026-12-04 "to check later").
It ends with the proposed night runs and three questions for him.
- Both day queues finished 2026-12-03 19:08 (all 9 runs exit 0). `checks/evaluate.py` re-run over all 20 runs; new `checks/per_seed.py` (rules per single run).
  Results in the slice log (entry 2026-12-04) and in the report. In short: `hot_A_b3e4_h1` with 3 seeds passes V, P1, P3 but **fails P2 (3 of 6)**; the per-target
  kernel reaches every target but overshoots at the weakest β (5e2) and fails P3; in the band every setting fails V (≈ +1 nat): repulsion at unlabeled points
  seems free only away from the data.
- Report: `docs/notes/slice_008_results.tex` + PDF, figures from `docs/notes/make_slice008_figures.py` → `docs/notes/figures/s008_*.png`, `s008_numbers.json`
  (run from the repo root with the exoplanets-jax python, CPU). Fold into the running notes when the slice closes.
- **Proposed night runs (waiting for Marco's OK, not implemented):** stage `night2` (seed 0): hot Apt β 1.5e2 and 5e1 (h₀,d), band A β 3e3 and 1e3 (h₀), hot B2 s = 0.1;
  then stage `night2s`: seeds 1, 2 for at most two settings that pass V and P at seed 0 (order hot Apt, band A, hot B2; smallest mean |log w|). ≈ 5.5 h.
  Needs: `checks/select_seeds.py` + the stages in `queue.sh`, a commit (OK), a fresh detached worktree; remove `run008` / `run008b` first (their queues are done).
- Uncommitted: slice log entry, `checks/per_seed.py`, the report and its figure script, this handoff, STATE.

## 008d. Day queues of slice 008 (2026-12-03, Marco's OK: 5–6 h of runs): done 19:08, evaluated 2026-12-04 (section 008e)
_Written right after the start, in case of a crash. The night queue of section 008n is done (evaluated; results in the slice log and the notebook)._

1. **Stage `day`** (band stage 2b: `band_A_b3e4_h1`, `band_A0_b3e4_h1`, `band_A_b1e4_h1`, `band_B2_s0.3`; then `hot_A_b3e4_h1_seed1`, `_seed2`), from
   `../Exoplanets_Marco_run008` (`0deb99f`), copy `/tmp/s008/queue_day.sh`, started 14:01, ≈ 3.5 h.
2. **Stage `pt`** (per-target kernel, hot, seed 0: `hot_Apt_b5e2_h1`, `_b2e3_h1`, `_b5e3_h1`), from `../Exoplanets_Marco_run008b` (`711d4ea`, the commit with the
   per-target code), copy `/tmp/s008/queue_pt.sh`, started by `/tmp/s008/after_day.sh` when the day queue's bash exits; ≈ 1 h 50 min, end ≈ 19:20.
Both write into the main checkout's `out/` (symlinks); log `out/queue.log`.

**If it crashed:** recreate the copies from the tracked script (stages `day` and `pt` are in `queue.sh` at `711d4ea`) and restart one after the other, each from
its own worktree (`day` needs no new code, so run008b can run both: `cd ../Exoplanets_Marco_run008b && mkdir -p /tmp/s008 && cp runs/2026_12_02_repulsion_unlabeled/queue.sh /tmp/s008/q.sh && nohup bash -c 'bash /tmp/s008/q.sh day; bash /tmp/s008/q.sh pt' >> runs/2026_12_02_repulsion_unlabeled/out/queue.log 2>&1 &`).
Complete runs are skipped, interrupted ones resume.

**After:** `checks/evaluate.py` (it picks up band and the per-target runs, arm A), the rule for the per-target kernel in the slice log (2026-12-03 15:00), the
notebook (band and per-target not shown yet), then `git worktree remove` both run worktrees (`--force`: untracked symlinks).

## 008n. Night queue of slice 008 (started 2026-12-03 00:56, Marco's OK): done 04:45, evaluated
_Written by the session that started the queue, right after the start (in case of a crash). Section 008 below is the day session; its step 1 is this queue._

**What runs:** the stage `night` of `runs/2026_12_02_repulsion_unlabeled/queue.sh` (hot, seed 0), one lane, from the detached worktree `../Exoplanets_Marco_run008`
(`0deb99f`; `data` → `../Exoplanets_Marco/data`, `runs/2026_12_02_repulsion_unlabeled/out` → the main checkout's `out/`), started with
`nohup bash /tmp/s008/queue_night.sh night >> runs/2026_12_02_repulsion_unlabeled/out/queue.log 2>&1 &`. The copy `/tmp/s008/queue_night.sh` has the same 7 new jobs as
the tracked script, **reordered** (Marco's OK; most informative first): `hot_A_b1e4_h1`, `hot_A0_b3e4_h1`, `hot_B2_s0.3`, `hot_B1`, `hot_A_b3e4_h10`, `hot_B2_s1`,
`hot_A0_b3e5_h10` (all `_seed0`). The four runs of `today` / `now` were skipped. About 18 s per epoch alone on the GPU (≈ 38 min per A run); end expected ≈ 05:00.

**Check:** `tail runs/2026_12_02_repulsion_unlabeled/out/queue.log` (lines `start` / `done … exit 0` / `=== queue night end`); per run `out/<run>/train.log`
(a complete run ends with `saved to`). `ps aux | grep queue_night` shows whether bash still runs.

**If it crashed** (WSL restart, power loss; `/tmp` is then empty): recreate the copy with the same order and restart. Complete runs are skipped, interrupted ones resume
from their checkpoint:
```bash
cd ../Exoplanets_Marco_run008            # never from the main checkout while editing there
mkdir -p /tmp/s008 && cp runs/2026_12_02_repulsion_unlabeled/queue.sh /tmp/s008/queue_night.sh
# optional: the reordered jobs_night (order above; the tracked order also works, only the order differs)
nohup bash /tmp/s008/queue_night.sh night >> runs/2026_12_02_repulsion_unlabeled/out/queue.log 2>&1 &
```
If a run exits non-zero for another reason than the CUDA backend (retried automatically), read its `train.log` before restarting.

**After the queue:** (1) from the main checkout `JAX_PLATFORMS=cpu PYTHONPATH=. $JPY runs/2026_12_02_repulsion_unlabeled/checks/evaluate.py`; (2) apply the choice rule
at seed 0 (slice file) and log the results; (3) `git worktree remove ../Exoplanets_Marco_run008` (it has untracked symlinks only: check `git -C ../Exoplanets_Marco_run008 status`
first; `--force` may be needed because of them) and update the worktree table; (4) then section 008 steps 3–5. Expected before the runs: no A run passes P2
(A 1e4 / h₀ at best T, CO, NH3 = 3 of 6; H2O / CO2 / CH4 hardly move with one kernel over all targets), so the per-target kernel is the likely next step.

## 008. Slice 008 science session (2026-12-02, 13:30–17:30): code, calibration, first five runs; night queue ready (started 2026-12-03, section 008n)
_Written by the slice 008 session at its end. Supersedes "Running now" in section 000h. Details and all numbers: the log in `docs/slices/008-repulsion-unlabeled.md`._

**Nothing was running at the end of this session** (the night queue was started later, section 008n). Everything of this session is committed (this handoff's commit; code in `37f067e`).

**Done:**
- Stage 0 (code, `37f067e`): per-spectrum μ-space kernel with fixed bandwidth (`train.repulsion_kernel`, `train.bandwidth`), repulsion at unlabeled `ood_val` inputs
  or at the training batch (`train.repulsion_points` unlabeled | batch; separate inference-mode forward pass, own RNG stream), bootstrap (`train.bootstrap`), random prior
  nets (`model.prior_scale`, `PriorNet`); w, hard targets and the V / P rules in `source_jax/eval/holdout.py`. Default path bitwise unchanged (checked against the old code);
  79 JAX tests pass on CPU.
- Stage 1 (no training): h₀ = 6.94e-4 (hot), 9.88e-4 (band); β from the gradient ratio on the **trained** slice 006 β = 0 ensemble (plan deviation: at init the fixed-bandwidth
  force is exactly 0): 3e4 / 3e5 / 3e6 ≈ 1 / 10 / 100 % (hot, A, 10 h₀). Files `runs/2026_12_02_repulsion_unlabeled/out/checks/{reference,calibration_*}.json`.
- Runs (hot, seed 0; `checks/evaluate.py` → `out/checks/evaluate.json`; β = 0 ood_test w = 1.72, 1.85, 1.55, 1.91, 2.92, 1.90):
  | run | V (val) | ood_test w (T, H2O, CO2, CH4, CO, NH3) | note |
  |---|---|---|---|
  | `hot_B2_s3` | fails (NLL +15) | 2.08, 0.47, 0.54, 0.63, 1.07, 0.63 | prior too big to cancel |
  | `hot_A_b3e5_h10` | fails (NLL +0.47) | 0.13, 1.36, 0.17, 0.05, 0.09, 1.36 | spread ×2–60 off the data, val spread ×1.02–1.08 |
  | `hot_A_b3e6_h10` | fails (NLL +0.49) | 0.06–0.36 | same, stronger |
  | `hot_A_b3e4_h1` | **passes** (NLL +0.07, RMSE ×0.97–1.00) | 0.41, 1.73, 1.44, 1.60, 0.79, 0.38 | P1, P3 pass; P2 fails (1 of 6) |
- **Findings so far (one seed):** repulsion at unlabeled held-out spectra does act there (unlike slice 006), stays there (validation spread unchanged) and transfers to other
  held-out planets. Strong pushes overshoot badly; the weak one is safe but uneven: T, NH3 too wide, CO near honest, H2O/CO2/CH4 unchanged. The repulsion term keeps
  growing to the last epoch (no restoring force at unlabeled points). Idea (not planned): one kernel per target.
- Run times: 37 min alone on the GPU for A (β = 0: 25 min); 3 parallel jobs + a foreign process: ≈ 100 min each.

**Next session (night queue), each step with Marco's OK:**
1. Stage `night` of `runs/2026_12_02_repulsion_unlabeled/queue.sh` = 7 new runs (A 3e4 / 10 h₀, A 1e4 / h₀, A0 3e5 / 10 h₀, A0 3e4 / h₀, B1, B2 s = 1, B2 s = 0.3); the four done
   runs are skipped. ≈ 4.3 h in one lane (suggested, power losses under load) or ≈ 3 h with `PARALLEL=2`.
2. Run it from a detached worktree (CLAUDE.md rule), checked this session that training reads only config, code and `data/` (split indices and caches live in
   `data/cleaned_up_version/`; slice 006 outputs are read only by the check scripts):
   ```bash
   git worktree add --detach ../Exoplanets_Marco_run008 <this commit>
   cd ../Exoplanets_Marco_run008 && ln -s ../Exoplanets_Marco/data data
   rm -r runs/2026_12_02_repulsion_unlabeled/out 2>/dev/null; ln -s ../../../Exoplanets_Marco/runs/2026_12_02_repulsion_unlabeled/out runs/2026_12_02_repulsion_unlabeled/out
   cp runs/2026_12_02_repulsion_unlabeled/queue.sh /tmp/s008/queue_night.sh   # never run the tracked script
   nohup bash /tmp/s008/queue_night.sh night >> runs/2026_12_02_repulsion_unlabeled/out/queue.log 2>&1 &
   ```
   (`/tmp` is cleared by a WSL restart: recreate `/tmp/s008/`.) Evaluate from the main checkout: `JAX_PLATFORMS=cpu PYTHONPATH=. $JPY runs/2026_12_02_repulsion_unlabeled/checks/evaluate.py`.
3. After the night: apply the choice rule at seed 0 (slice file), then stage 2b (band) and stage 3 (seeds 1, 2); consider the per-target kernel.
4. Housekeeping: rebase onto 007 done 2026-12-03 (Marco's OK); Readme stage names fixed (`now`/`night`). Still open: close 006 → 007 → 008 into `main` (dependency order, each step with OK).
5. Not yet written: RESULTS entry, notebook `notebooks/slice_008_repulsion_unlabeled.py`, notes section (after the seed-0 grid is complete).

**Gotcha learned:** editing a queue script while bash runs it executes garbled lines (happened at the end of `today`, harmless). Run queues from a copy.

## 000h. Session of 2026-12-02 evening (main checkout): housekeeping across slices 007 and 008
**What happened, in order (Marco's requests):**
1. A short summary of the slice 007 plan. The session started in the main checkout, read this branch's (outdated) handoff and plan and summarized those. Asked to
   move it to 007, it found the 007 worktree 5 commits ahead (TauREx order corrected, Gaussian output first, layout-diversity scan, network figure) and
   rewrote the summary against the current plan there. Lesson, now a rule: start a session in the worktree of the slice it works on.
2. **Commits, each with Marco's OK** (nothing pushed):
   - 007: `9c8c88b` `docs/plans/BinningIndependent_summary.{tex,pdf}` (5 pages: figures, roadmap of stages, held-out layouts, Q1/Q2, decision rule, open decisions);
     `914283a` worktree rules.
   - 008: `37f067e` **slice 008 code, tests, run directory, slice log** (the parallel slice 008 session's work, uncommitted until then). Committed while the queue ran
     (committing changes no files); `/tmp/s008/queue_running.sh` is identical to the committed `runs/2026_12_02_repulsion_unlabeled/queue.sh`;
     `tests_jax/test_slice008.py` + `test_eval_holdout.py` (25 tests) pass on CPU. So the running run uses exactly this commit's code.
   - 008: `dfa8f09` worktree rules (same diff as `914283a`; a rebase will skip one of them).
   - 008: `8c5a681` Marco's PowerPoint save of `docs/slides/repulsive_ensembles/repulsive_ensembles.pptx` (13:56). `01c2d23` ports its only real edit into
     `build_deck.js`: slide 51, yellow highlight on "repulsion changes nothing here". New markup in `rich()`: modifier `Y` = yellow highlight, like `B` = bold
     (`[iY:..]` = italic + highlight). A rebuild (to `/tmp`) matches the PowerPoint save on all 72 slides and the notes, compared shape by shape (text, formatting,
     positions, images by hash); the rest of PowerPoint's changes are serialization (renamed / merged images, 74 → 71). The message of `8c5a681` ("build_deck.js
     does not contain these edits yet") is superseded by `01c2d23`.
3. **`CLAUDE.md`: new section "Parallel slices and worktrees"** (one worktree per slice from the slice it depends on; session-start check of worktree and branch;
   a worktree a queue runs from is frozen, better run queues from a detached worktree at a commit; never edit a running queue script; per-slice sections in the
   shared docs; merge in dependency order).
4. Marco asked what "the Ariel planet table" in the plan is: the per-spectrum R_p, R_⋆, M_p (and star) of our 105,887 spectra, which `labels.csv` lacks and Stage 1's
   check against our data needs. Our data is *modelled after* the Ariel Big Challenge database (Forestano et al.), so the parameters may only exist with whoever
   generated the spectra. The summary now says "per-spectrum planet parameters" (the full plan still says "planet table of the Ariel Big Challenge database").

**Running now:** `hot_A_b3e4_h1_seed0` (A, β = 3e4, h = h₀), stage `now` of `/tmp/s008/queue_running.sh`, started 16:22 from the main checkout. Next stage `night`
(see the slice 008 log, entry 16:22).

### Next steps (each with Marco's OK)
1. While the queue runs: nothing in the main checkout except docs.
2. After the queue: `runs/2026_12_02_repulsion_unlabeled/Readme.md` still names the stages `today` / `2a`; the queue now has `now` / `night`.
3. Rebase `slice-008-repulsion-unlabeled` onto `slice-007-binning-plan` (only when nothing runs from the main checkout). Expected conflicts: `docs/HANDOFF.md`,
   `docs/STATE.md` (merge the per-slice sections by hand), `docs/RESULTS.md` if 008 adds entries. Afterwards the main checkout has the current plan too.
4. Close 006 → 007 → 008 into `main`, in this order.

### For Marco to decide (new)
- Who generated our 105,887 spectra, and do the per-spectrum R_p, R_⋆, M_p still exist? (Needed for slice 007 Stage 1; asked this session, no answer yet.)
## 00000. Session of 2026-12-02 evening (run from the main checkout): short summary of the plan, worktree rules
**Committed** (Marco's OK each time; nothing pushed): `9c8c88b`, `914283a`.
- **`docs/plans/BinningIndependent_summary.{tex,pdf}`** (5 pages; build from `docs/plans`: `latexmk -pdf -auxdir=/tmp/binning_summary_aux BinningIndependent_summary.tex`).
  Marco: the plan without big paragraphs, mostly what we want to do, the important figures. Contents: goal box, Fig. 1 (concept), WASP-39b and bin-width
  figures with bullets, measurement model + tokens + pipeline diagram, Fig. 5 (network), the network as bullets, the layout shortcut + diversity scan, a
  roadmap diagram of Stages 0a–3, Stage 2 held-out layouts as a table, Q1/Q2 table, decision rule, open decisions. Glossary, literature, the bin-order
  diagnostic and the appendix are left out. **When the plan changes, update the summary too.**
- The summary was first written from the outdated plan on `slice-008-repulsion-unlabeled` (the session started in the main checkout) and then rewritten here
  against `0e4d215`. Hence the new `CLAUDE.md` section "Parallel slices and worktrees" (`914283a`, same diff as `dfa8f09` on 008).
- Marco asked what "the Ariel planet table" is: the per-spectrum R_p, R_⋆, M_p of our 105,887 spectra (`labels.csv` has only the six targets), needed only
  for Stage 1's check against our data; Stages 2–3 need only the simulator. Our data is *modelled after* the Ariel Big Challenge database (Forestano et al.), so
  the parameters may only exist with whoever generated the spectra. The summary says "per-spectrum planet parameters" now; **the full plan still says "the
  planet table of the Ariel Big Challenge database"** (Sec. 2, Stage 1, Sec. 7): align it in the next plan revision.
- **Open for Marco (new):** who generated our 105,887 spectra, and do the per-spectrum R_p, R_⋆, M_p still exist?
- Slice 008 got its first commits on its own branch the same evening (see that branch's handoff); the plan of record for merging: rebase 008 onto the tip of
  007 when no queue runs, then close 006 → 007 → 008.

## 0000. This session (2026-12-03): Marco's four points on the plan; one CPU run of the old ensembles (no GPU used)
**Setup:** as in 000: worktree `../Exoplanets_Marco_007` (branch `slice-007-binning-plan`), `data` is an untracked symlink to the main checkout's
`data/` (never commit it). The old 2025 checkpoints are read from the main checkout (`runs/` outputs are gitignored, not in the worktree).
**The current plan PDF is only in the worktree** until 007 is merged; the main checkout still has the old one.

**Committed** (Marco's OK each time: "write a handoff and commit"; nothing pushed): `6780294` (the four points below) and a second commit with the
follow-up (Sec. 2 mentions the old file order once; see the end of this section).

**What changed** (`docs/plans/BinningIndependent.tex` + PDF, now 29 pages; details in the slice 007 log):
1. **Exact file names** wherever a file is meant (Marco: say "obs_wasp39b_rebinned_taurex_flux.npy", not "the TauREx flux file"): the four rebinnings in
   `data/wasp_39b_rebinning/`, `data/cleaned_up_version/wavelengths.npy`, `labels.csv` + split files, the `wasp39b_predictions*.npy` paths. Keep doing this.
2. **WASP-39b with the TauREx files in the correct order** (Marco: only if easy, little emphasis). New `docs/plans/predict_wasp39b.py`
   (run from the worktree root: `CUDA_VISIBLE_DEVICES= PYTHONPATH=. ~/miniconda3/envs/pennylane/bin/python docs/plans/predict_wasp39b.py --root
   ../Exoplanets_Marco`; reproduces the stored 2025 predictions to 1e-4 first), output `docs/plans/figures/wasp39b_predictions_2026_12_02.json`.
   Table 1 rows for TauREx now use the correct order. **Result:** both files give nearly the Spectres answer (noise-free: within 110 K, 0.35 dex,
   NH3 0.7 dex; input noise: within 30 K, 0.3 dex) ⇒ the 4.5 dex / 900 K jumps were the ordering. Linear interpolation vs bin averages still moves CO by
   3.7–3.9 dex (noise-free) / 1.7–1.8 dex (input noise). Page-1 summary now "up to 3.9 dex between sensible rebinnings". RESULTS entry 2026-12-02.
   Stage 1 "rerun TauREx's binners" marked low priority.
3. **"Can the network just recognize the layout?"** (Marco: with bins computed deterministically from a fine spectrum, does it learn a classifier + one
   network per binning?). New paragraph in Sec. 5: the shortcut is correct on training layouts and fails only off them (= what held-out layouts test);
   the network never sees two binnings of one atmosphere, so what it can learn is the physics of one bin; the real risk is our response K_i vs the real
   instrument (shared by the reference, visible only on real data). Countermeasure: completely random layouts, fresh per example, besides the templates
   (added to Stage 0b and Stage 2 layouts). Test: **layout-diversity scan** in Stage 0b (K = 1, 3, 10, 100 layouts vs fresh per example, same number of
   atmospheres), interpolation along R, merge check (y' = By must not narrow the posterior on average).
4. **Output: Gaussian with full covariance first, flow only if needed** (Marco: why a flow, why not simpler / plain regression?). New paragraph "Why
   not plain regression, and why not a flow from the start": MSE gives only the mean (no error bar, Q1/Q2 impossible); the NLL-optimal Gaussian has the
   true posterior mean and covariance; a flow only for shape (upper limits, curved degeneracies, multimodality), decided by the 0b reference. Flow
   mentions made consistent (Fig. 5 caption, "How we would build it", 0b, Sec. 7 item "Output").
- Also fixed: splitting a bin into k bins with sqrt(k) larger errors keeps the wide bin's information and can add more (was "unchanged"); table numbering
  (glossary longtables made Table 1 "Table 5"; `\setcounter{table}{0}` before Sec. 2).

**Follow-up in the same session** (Marco: mention the reversed order once, then stay with the correct order; no more comparisons with the wrong
one): Sec. 2 rewritten. One paragraph "A correction" says what happened (files in TauREx's order, descending wavelength, read ascending in 2025;
those predictions not usable; evidence in one sentence); afterwards the TauREx files are only used in the correct order: Table 1 has four rows per
ensemble, Fig. 2 redrawn without the wrong-order curve (`make_binning_figures.py`; numbers files byte-identical), script renamed
`docs/plans/predict_wasp39b.py`, output `docs/plans/figures/wasp39b_predictions_2026_12_02.json`. **Keep it that way in notes and slides:** no
"reversed" / "as stored" comparisons. Also corrected: TauREx simple (plain mean of the points) is 10 ppm from the top hat (median), not 1 ppm. PDF 28 pages.
Committed separately (Marco's OK), after `6780294`.

### For Marco to decide (new)
- Nothing new beyond the open items of 000 and 0 below (review of the plan, Sec. 7 decisions, slice notebook, merge of 007 into 008 / main).

### Next steps that need no GPU (unchanged from 000, updated)
- Slice notebook `notebooks/slice_007_binning_plan.py` (rebinning diagnostic, the WASP-39b predictions, Fig. 1 and Fig. 5).
- Stage 0a code in `source_jax/` (generator, binning operator, layouts incl. random layouts, full-covariance Gaussian head, Deep Sets encoder) with tests.
- Literature check of all dagger references.

## 000. This session (2026-12-02/03): slice 007, network figure; no runs (GPU used by the slice 008 session)
**Setup:** the main checkout (`Exoplanets_Marco/`) is on `slice-008-repulsion-unlabeled` with the other session's uncommitted work, so this session used a
**git worktree** `../Exoplanets_Marco_007` on `slice-007-binning-plan` (created with `git worktree add`). `data` there is a symlink to the main checkout's
`data/`; it shows as untracked and **must not be committed**. The plan PDF with the new figure is only in the worktree until 007 is merged
(Marco first opened the old PDF in the main checkout).

**Committed** (Marco's OK each time; nothing pushed):
- `4d07ecc` "Slice 007: add a figure of the network to the plan"
- `fc85690` "Slice 007: redraw the Transformer variant of the network figure"
`slice-008-repulsion-unlabeled` branched from `6105e2b` and does **not** have these two commits.

**What changed in the plan** (`docs/plans/BinningIndependent.tex` + PDF, now 27 pages):
- **New Fig. 5** in Sec. 5 (`docs/plans/make_network_figure.py` -> `figures/binning_network.{pdf,png}`; imports `make_concept_figure.py`; run from the repo
  root with the exoplanets-jax python). Top: a the two toy binnings of Fig. 1 (fine 20 bins, coarse 4 bins) -> b one token per bin as a row
  (log lambda, log dlambda/lambda, y, log sigma) -> c the encoder as a funnel ("20 tokens in, 8 numbers out" / "4 tokens in, 8 numbers out") -> d summary h
  (column of 8) -> e output q (Gaussian with full covariance in Stage 0a, later a flow) -> f posterior (the exact one of Fig. 1d, "trained to match").
  Bottom strip, three ways to build the encoder: c1 Deep Sets (phi per token -> code -> sum -> rho -> h; "the plan starts here"), c2 Transformer drawn as
  BERT / ViT (tokens -> embed + positional encoding -> learned summary token S joins -> encoder block x L (self-attention + MLP) -> only the output of S is h;
  "comparison"), c3 GRU/LSTM (cells in wavelength order, last state is h; "not planned"). h goes to the same q in all three (the counterpart of ViT's MLP head;
  c2 needs no rho). Tokens and the vectors inside the networks are rows; only h is a column (stated in the caption). Colours of h come from an untrained random phi.
- **New paragraph "Which encoder"** in Sec. 5 (replaces "Alternatives (1)"; the other alternatives renumbered): what each option can and cannot do
  (Deep Sets exact only if the code is as long as the largest set; mean / max pooling; Transformer cost ~n^2, Perceiver for long lists; RNN order-dependent,
  sequential, long memory). Plan unchanged: Deep Sets first, Transformer as the comparison, a hybrid (attention layers + sum) in between.
- **Notation fix:** the weights of q were also called phi (glossary NPE entry, symbol table, loss); they are now psi.
- **New dagger references** (from memory, not in `references/`, unverified): Wagstaff 2019, Set Transformer (Lee 2019), Perceiver (Jaegle 2021),
  BERT (Devlin 2019), ViT (Dosovitskiy 2021). Add them to the literature check to-do.

**Marco's questions answered in the session** (no plan change beyond the above): summing the codes is the standard Deep Sets choice and fits the
sum-over-bins likelihood; any sequence-to-fixed-size encoder works in principle (Transformer yes, RNN possible but not recommended); the Transformer
needs no extra head beyond q.

### For Marco to decide (new)
1. Draw h as a row too (fully consistent with the tokens)? Needs the funnels in c redrawn; offered, not done.
2. When to merge slice 007 commits into slice 008 / main (both branches now diverge from `6105e2b`); remove the worktree afterwards
   (`git worktree remove ../Exoplanets_Marco_007`, after deleting the `data` symlink).
3. Still open from before: everything in section 0 "For Marco to decide (slice 007; plan Sec. 7)", incl. the slice notebook
   `notebooks/slice_007_binning_plan.py` (not written; required to close the slice).

### Next steps that need no GPU
- Slice notebook `notebooks/slice_007_binning_plan.py` (rebinning diagnostic; could also show Fig. 1 and Fig. 5).
- Stage 0a code in `source_jax/` (generator, binning operator, layouts, full-covariance Gaussian head, Deep Sets encoder) with tests; training is minutes on CPU.
- Literature check of all dagger references (now including the five new ones).

## Marco's own to-do (noted 2026-12-02, at his request)
- **Read the slice 008 results report `docs/notes/slice_008_results.pdf`** (added 2026-12-04, at his request) and answer its questions (night runs, band / WASP-39b, a third held-out region).
- **Slice 006 review: started 2026-12-02** (section 00). He has looked at the notebook (HTML export) and asked for the changes below; he has not said yet whether
  to close the slice. **Do not close slice 006 without his OK.**
- Review the plan `docs/plans/BinningIndependent.pdf` (slice 007) and take the decisions in its Sec. 7.
- Give the OK (or changes) for the slice 008 plan, its rules and its branch (section 00).

## 00. Latest session (2026-12-02, night): slice 006 review, re-analysis, slides, slice 008 plan
**Committed** (Marco's OK): `f2fb135` "Slice 006: per-spectrum hold-out analysis, notebook plots, slides; plan slice 008", on `slice-007-binning-plan`
(the current branch, which already contains all of slice 006). `slice-006-hold-out` itself does **not** have it: if Marco wants slice 006 closed from its own branch,
cherry-pick `f2fb135` (offered, no answer). Nothing pushed. This handoff is committed separately.

**What happened, in order (Marco's requests):**
1. Read the handoff; suggested what to look at for the slice 006 review.
2. Exported the notebook to HTML (`marimo-to-html` skill, `--no-code`; `notebooks/slice_006_repulsion_hold_out.html`, gitignored, 23 charts).
3. Notebook changes (`notebooks/slice_006_repulsion_hold_out.py`, `marimo check` clean, HTML re-exported and every new section looked at in a headless-Chromium screenshot):
   - section 1: lr schedule plots stacked and larger;
   - section 3 redrawn: per region a top panel (β = 0: error black, claimed σ_tot purple, σ_stat light purple dashed, **error of the all-data ensemble grey dotted**)
     and a bottom panel (typical over-confidence for all three ensembles); text explains the different averages and the relation to r ≈ 10 of section 4;
   - new 3a (T, three ensembles side by side), 3b (all six targets along T: absolute values + over-confidence), 3c (single spectra with ±1σ bars and pulls),
     3d (pull quantile bands along T, all targets). A shared data cell holds `curve_df`, `ratio_df`, `spec` (per-spectrum ensemble predictions of every hold-out run,
     key (region, variant label, seed)) and the helpers `abs_panel`, `ratio_panel`, `shade`, `x_T`.
4. **Measurement problem found and fixed:** off the data σ_tot is very uneven (hot T: median 33 K, 1 % above 1,830 K; CO2: median 0.018 dex, 99th pct 4 dex), so bin
   averages mislead: RMSE / *median* σ made the abundances look 10–20× over-confident even on validation spectra; RMSE / *RMS* σ says "too wide" for hot CO2 (0.21)
   while most spectra are over-confident. Curves now use RMS σ (honest ⇒ black = purple), and the over-confidence is measured **per spectrum: w = median |pull| / 0.6745**.
5. **Findings (RESULTS 2026-12-02, no new runs; also in the slice 006 outcome draft):** held out, w ≈ 2 for *every* target in hot (T 1.8, H2O 2.1, CO2 1.8, CH4 2.0,
   CO 3.1, NH3 2.1; validation 0.54–0.78), and 3.8 for T in the band (abundances unaffected). **Repulsion barely acts at all at these β**: σ_stat with / without on
   validation ×1.02–1.04 (loglik 3e4), ×0.99–1.02 (μ 1e3); held out within the seed scatter. Reasons written into the outcome (training points only, β small, batch kernel
   with adaptive bandwidth). Corrected on the way: loglik 1e5 made σ_stat **2.4×** larger (59 vs 24 K), not "doubled".
6. **Slides** (`docs/slides/repulsive_ensembles/`, now 72 slides): main slides 50–54 (hold-out design; T in both regions; every target in hot; shared bias in the gap;
   why repulsion did not help + slice 008), backup 70–72 (band per target, hot pull bands, hot single spectra); "To take home" bullets updated. Figures from the new
   `make_holdout_figures.py` (runs the notebook with `app.run()`, reuses its data and helpers, renders with vl_convert in Calibri from `/mnt/c/Windows/Fonts`;
   writes `assets/ho_*.png`, tracked). Rendered in PowerPoint and looked at (50–55, 70–72). Before the rebuild: deck unchanged since its build, only an empty
   presentation open in PowerPoint.
7. **Slice 008 planned** (`docs/slices/008-repulsion-unlabeled.md`, status planned, in the slice index and STATE). Marco: "**let's allow β to slightly hurt validation**".
   Arms: A = repulsion at the unlabeled `ood_val` inputs (μ space, kernel per spectrum, fixed bandwidth h ∈ {1, 10, 100} × h₀, h₀ = β = 0 spread on val), A0 = the same
   at the training batch (control: does the place matter?), B = bootstrap and random-prior networks at β = 0. β from a gradient-ratio calibration (1 / 10 / 100 % of the NLL
   gradient). Rules fixed: V1 member val NLL ≤ β = 0 + 0.3, V2 val RMSE ≤ 1.15× every target, V3 no broken member; P1 σ_stat up beyond the seed range, P2 |log w| ≤ 0.7×
   β = 0, P3 ood RMSE ≤ 1.2×, on more than half of the hard targets (hot: all six, band: T); judged on `ood_test` (A trains on the `ood_val` inputs).
   Stages: code + tests (β = 0 path bitwise unchanged) → calibration → hot seed 0 (~10 runs, ~6 h) → band seed 0 (~4) → seeds 1, 2 (~12, ~7 h).

### For Marco to decide (new)
1. Slice 008: OK for the plan and rules? Branch `slice-008-repulsion-unlabeled` from `slice-006-hold-out` (needs the hold-out code; `main` does not have it)?
2. Cherry-pick `f2fb135` onto `slice-006-hold-out`, or merge 006 + 007 in order from `slice-007-binning-plan`?
3. Close slice 006 (then merge into `main` and push, each step with his OK)?
4. Still open from before: the "2–7× too small" wording in the RESULTS 2026-11-27 heading, STATE, IDEAS item 3 and notes Section 12 (section 0b). The per-spectrum numbers
   (≈ 2× hot, ≈ 4× band for T) are now the ones to quote. Notes Section 12 does not have the new plots / numbers yet.

## 0a. Latest (2026-12-02, evening): Claude's review worked into the plan (uncommitted)
Marco asked for a review; Claude's points 1–10 are now in `docs/plans/BinningIndependent.tex` (+ PDF, 25 pages); list in the slice 007 log.
Main changes: our labels lack R_p/R_star/M_p (Stage 1 needs the Ariel Big Challenge planet table); explicit prior + context inputs + R_p as output
for Stage 2; summed encoder justified (log-likelihood is a sum over bins); positional encoding; held-out (c) redefined; Q2 in units of the reference width.
**New Stage 0b at Marco's request:** a prototype on our own synthetic spectra before simulator access: d = r + h ln(κ_c + Σ 10^x_k κ_k), three
synthetic absorbers, synthetic instruments, nested-sampling reference (needs `dynesty`, not installed). Next step if Marco agrees: implement Stage 0
(generator, binning operator, layouts in `source_jax/`, with tests). Nothing committed yet.

## 0. Slice 007: plan for a binning-independent model (sessions of 2026-12-02)
**Goal of the slice:** a reviewed plan for one network that reads a transmission spectrum on the bins it was published with (any binning, with per-bin
errors) and returns the posterior a reference retrieval would give for exactly those bins; plus whether its ensemble spread flags unfamiliar binnings.
Planning only; no training yet. Slice file: `docs/slices/007-binning-independent-plan.md` (plan, log, open to-dos).

**Git (all local, nothing pushed):** `main` = `origin/main` = `7f89d1a` (up to slice 005). `slice-006-hold-out` = `db1deae` (slice 006 + SBI-ideas files;
committed, not closed, not merged). `slice-007-binning-plan` branched from `db1deae`: `bc221ce` (first plan version) + the commit of this session
(rewritten plan, Figure 1, handoff, STATE). If slice 006 changes after Marco's review, rebase 007 onto it.

**The plan** (`docs/plans/BinningIndependent.tex` + PDF, 22 pages; build from `docs/plans`: `latexmk -pdf -auxdir=/tmp/binning_plan_aux BinningIndependent.tex`).
Rewritten this session after Marco's comments: (1) **we will have access to the simulator(s)**; (2) no mention of Codex or of how the plan grew;
(3) accessible for a theoretical physicist who is not a statistician; (4) a fancier Figure 1; then (5) no tuned toy, and (6) no "table" for data.
- Structure: "In plain words" box, Figure 1, "The plan on one page" box; Sec. 1 glossary (inference; uncertainty and its checks; spectra and bins;
  symbols); Sec. 2 why it matters (WASP-39b rebinning, Table 1 of old predictions, our 52 bins); 3 literature († = not in `references/`, unverified);
  4 measurement model (y = A_G d + ε, merges y' = By, C' = BCBᵀ); 5 network (tokens per bin, Deep Sets + flow, ensemble, fixed-slot CNN baseline,
  fixed scaling); 6 experiments; 7 needs and decisions; Appendix: transfer between simulators. Every section opens with an "In plain words" box.
- **Stages:** 0 exact linear-Gaussian toy (posterior is a formula) → 1 simulator set up and checked: reproduce a few hundred of our 105 887 spectra on
  the 52 bins; run TauREx's binners on WASP-39b (settles the order question below); fix the stored resolution (rough: R ≈ 3000, ~10⁴ points, 10⁵ spectra
  ≈ 4 GB); time one simulator call and one reference retrieval. A 52-bin subset/merge run without simulator is only a code shakedown in parallel →
  2 benchmark: split by planet first; training binnings = instrument templates (Ariel-like 52, NIRSpec PRISM/G395H, NIRISS SOSS, MIRI LRS) + perturbations;
  held-out (a) familiar + new noise, (b) stronger perturbations, (c) unseen template, (d) finer than training, (e) + slice 006 temperature hold-out;
  reference retrievals (nested sampling) on a subset (number set by the Stage 1 timing); per-binning network = performance comparator only →
  3 real data (native vs coarse: does the network reproduce the *effect* of binning). Q1 posterior fidelity, Q2 does ensemble spread predict
  network-vs-reference discrepancies. Decision rule fixed before runs.
- **Figure 1** (`docs/plans/make_concept_figure.py` → `figures/binning_concept.{pdf,png}`; run from the repo root with the exoplanets-jax python):
  exact toy d = r + a f(λ), two bands with line structure; (a) high-res spectrum, (b) fine binning (20 bins), (c) coarse binning (4 uneven bins
  [0.5, 2.2, 4.0, 6.0, 9.5]), arrows through "one trained network", (d) exact posterior ellipses with prior and truth. Nothing tuned (Marco disliked an
  earlier version where band 2 and the edges were tuned to make all coarse bins equally deep); coarse sd ≈ 4× fine, corr(r, a) = −0.97. Bin averages
  cross-checked with a second quadrature. In the PDF at 0.9 \linewidth so it stays on page 1.

**WASP-39b rebinning finding** (unchanged; `docs/plans/make_binning_figures.py`, outputs `figures/binning_{wasp39b,grid}.png`,
`binning_summary_2026_12_02.json`, `binning_wasp39b_diagnostic_2026_12_02.csv`, `binning_spectres_check_2026_12_02.json`; test
`tests_jax/test_binning_diagnostic.py`): the two TauREx-binned files match standard bin averages **only with their 52 values reversed** (ascending
wavenumber): flux file vs overlap-weighted average median 0.9 ppm, simple file vs mean of points inside median 0.0 ppm. The notebooks paired them with
ascending wavelengths (37/38 of 52 bins outside their contributing range; CO₂ bin 2.14 % instead of 2.23 %). **Not proven** (no record of the original
call); historical files untouched. Linear interpolation and Spectres agree with the top-hat average to ≈ 20 / 0.6 ppm (median). The 3.9-dex CO shift between
two consistent rebinnings (old dropout-era ensemble) shows sensitivity only; needs a control on held-out simulated spectra. Local
`data/observation_wasp39b.npy` has no uncertainties and no bin widths.

### For Marco to decide (slice 007; plan Sec. 7)
1. Review the plan PDF. Scope: own paper, the "instruments" part of SBI idea 1/2, or later?
2. Simulator setup: which simulator(s), versions, opacity data, where they run, compute budget for reference retrievals.
3. Noise: noise slice first, or noise directly here via an instrument noise model per binning?
4. Who made the TauREx-binned WASP-39b files, and how? (Or settle it in Stage 1 by rerunning the binners.)
5. Delete `docs/plans/BinningIndependent_codex_original.tex` (the original draft; no longer referenced by the plan)? Not done without his OK.
6. Open to-dos in the slice file: source data products (widths, uncertainties), sensitivity control, literature check of the † references,
   the slice notebook `notebooks/slice_007_binning_plan.py` (required before the slice can be done; not written yet).

## 0b. Session of 2026-12-01: paper ideas on simulation-based inference
Earlier on 2026-12-01 (other session, committed in `fbfdbf9`): one-page summaries of all reference papers, papers sorted into `references/papers/{sbi,uq}/`.
This session: Marco asked for an SBI method not yet used for exoplanets, or another good paper idea, based on the SBI summaries.

- **New note `docs/notes/paper_ideas_sbi.tex`** (+ PDF, 11 pages; build from `docs/notes`: `latexmk -pdf -auxdir=/tmp/paper_ideas_aux paper_ideas_sbi.tex`).
  Each idea starts with an "In plain words" box (Marco's request: no specialist terms, for a theoretical physicist), then a technical pitch.
  1. **Recommended: "Do amortized retrievals know what they do not know?"** Test flow-based SBI posteriors (single NPE / flow matching, deep and repulsive ensembles of flows)
     with our slice 006 hold-out protocol, an N_train scan and WASP-39b. All exoplanet SBI papers train one network on 10^6–10^7 spectra and check calibration only in
     distribution. Needs the noise slice first and a flow head in JAX (`flowjax` is Equinox-based). Hypotheses H1–H4 written down.
  2. **Compositional score-based (diffusion) posteriors** to combine instruments at inference time (Geffner et al. 2023); first test on our 52 bins split into
     instrument-like groups (figure `ideas_bins`); the real application (WASP-39b, four JWST instruments) needs a forward model (TauREx).
  3. **Repulsion at the target spectrum** (= IDEAS item 3), as a small slice / one section of paper 1.
  Plus a table of what is taken (NPE/FMPE/NRE, SBI on WASP-39b incl. NEXONN arXiv:2611.23818 and arXiv:2610.02245, noise conditioning, model comparison).
- **Novelty is not verified:** everything outside `references/` comes from web-search snippets (1 Dec 2026), not full texts; bibliographic details of the † references are
  from the search or from memory. Before committing to an idea: download and summarize Hermans 2022 (arXiv:2110.06581), Delaunoy 2024 (2408.15136), DRO-NPE (2605.28516),
  Cobb 2019 (1905.10659), NEXONN (2611.23818), arXiv:2610.02245, Geffner 2023 (2209.14249); check the papers citing Vasist 2023 / Gebhard 2024.
- **Checked at Marco's request: no dropout-era conclusion is in the note.** All own numbers are from slice 006 (RESULTS 2026-11-27; hold-out configs have `dropout = 0.0`).
  Corrected in the note: the growth comparison (error bars fall behind the errors by 2.7–4.9× hot, 6.5× for T in the gap; abundances in the gap hardly affected) is **not**
  "the error bars are 2–7× too small": in distribution σ_tot is too wide (pull 0.57–0.79), so in absolute terms T error bars are ≈ 1.8× (hot) / ≈ 4× (gap) too small
  (rough, from the medians). Repulsion statement limited to what was tested; μ-space collapse attributed correctly (slice 005, β = 1e4); β of a flow must be rescanned.
- **Same overstatement still in** the RESULTS 2026-11-27 heading, STATE, IDEAS item 3 ("error bars 2–7× too small there"), the take-away of notes Section 12, and section 7
  below. Not changed (slice 006 is under review); Claude offered to fix them, no answer yet.
- New figures: `docs/notes/make_ideas_figures.py` → `docs/notes/figures/ideas_bins.png`, `ideas_compose.png` (schematic; bins from `data/cleaned_up_version/wavelengths.npy`;
  run from the repo root with the `exoplanets-jax` python). The note also uses `res_holdout.png` (slice 006).
- Committed: the note in `785cbf3`; its figure script, figures and PDF (and `res_holdout.png`) on 2026-12-02 in `db1deae`. It now builds from a clean checkout.

### For Marco to decide (new)
- Which paper idea (Claude: idea 1, after closing slice 006, idea 3 and the noise slice).
- Fix the "2–7× too small" wording in RESULTS / STATE / IDEAS / notes Section 12?

## 1. Where we stand
Nothing is running. Branch `slice-006-hold-out` (from `main` = `origin/main` `7f89d1a`); **committed 2026-12-02 as `db1deae`** (not merged, not pushed,
slice not closed). Tests: 54 JAX tests pass on CPU. `marimo check` of `notebooks/slice_006_repulsion_hold_out.py` is clean; the notebook runs
end to end (charts rendered and looked at). Notes PDF rebuilt (32 pages, no undefined references).

Marco's last instructions (2026-11-26 18:20): "go ahead [with the 12 h plan], don't ask me again for the next 12 h; generate a marimo notebook with nice plots and explanations for this slice."
Earlier: A, B, probably C on this branch; noise (D) is a new slice; plan ahead and write good ideas down.

## 2. What happened overnight (details: slice file log, RESULTS 2026-11-26 and 2026-11-27)
- **Stage 0, schedule** (`runs/2026_11_26_lr_decay`): constant_decay at 6e-4 (RMSE 15–50 % worse than cosine) and 1e-3 (unstable, NLL −25.4) both fail the rule fixed beforehand →
  everything else used **cosine with restarts** (123 epochs, 1e-3, 52 bins). B (N_train with a new schedule) skipped (cosine was scanned in slice 005).
- **Hold-out test** (`runs/2026_11_26_hold_out`, 18 runs, 3 seeds × {β = 0, loglik 3e4, μ 1e3} × {hot T > 2000 K, band 1000–1200 K}): off the data the error bars grow 2–3.5× (hot)
  or 1.8× (band, T) while the errors grow 7–12×; coverage of ±1σ 0.25–0.48 (hot), 0.10 for T in the band; in the band all networks share a bias (T ≈ 10 K too high,
  mean pull +2.5). **Repulsion: no effect** off the data. Rules: O2 fails in hot; band not judged (O0 is RMSE-based and the val RMSE is set by T > 3000 K spectra; see below).
- **New β = 0 reference** (full data, cosine, 52 bins): `cos52_seed0`, `full_b0_seed{1,2}`: member val NLL −27.63 / −27.48 / −27.59 (52nd bin gains 0.29 vs 51 bins).
- **Stage 6, exploratory, seed 0:** loglik 1e5 in hot widens T (coverage 0.42 → 0.61) but breaks a member (CO val RMSE 2 dex); co2 cut (log X_CO2 > −4.5) milder (error bars 1.3–2.1× too small).
- **Found on the way:** the T RMSE (≈ 50 K, all tables so far) is set by the 2 % of spectra above 3000 K (≈ 2 K below 2000 K). σ_stat ranks the errors well off the data
  (rank corr. ≈ 0.8) but is too small; a σ_stat weight fitted on one held-out region transfers for T only (√c ≈ 3.5; band T coverage 0.10 → 0.66).

## 3. For Marco to decide
1. **Review slice 006** (outcome draft in `docs/slices/006-repulsion-hold-out.md`; notebook; notes Section 12). Close it? (Then merge into `main` and push, each step with his OK.)
2. ~~Commit the slice-006 work~~ done 2026-12-02 (`db1deae`).
3. **Default schedule for new configs:** the code default is `constant_decay` (since 2026-11-26), but the experiment kept cosine. Set the default back to `cosine_restarts`?
   (CLAUDE.md describes the current default.)
4. **Two rule designs that did not work as intended** (kept as fixed, reported honestly): O0's "≥ 4 of 6 targets" (corrected before results to "the held-out label") and O0's
   RMSE basis (defeated in band by the T > 3000 K tail). For future hold-out rules: compare with the full-data model on the same spectra and use median-based measures.
5. **Next work** (IDEAS "Towards WASP-39b", in proposed order): (a) repulsion also at *unlabeled* points (held-out inputs; later the WASP-39b spectrum), in μ space with a
   fixed bandwidth, tested in the hold-out setup; (b) the noise slice (label noise of known size first, Butter Sec. 3.1; then spectral noise like the observation);
   (c) is WASP-39b in distribution (nearest-neighbour distance, σ_stat vs test; SO₂ at 4.05 µm, bin 4.03 µm); (d) the σ_stat-weight idea with a third region.
   Claude's suggestion: (a) is the direct follow-up of this slice; (b) is needed for WASP-39b regardless.

## 4. Read first (new session)
0. For slice 007: `docs/slices/007-binning-independent-plan.md`, then `docs/plans/BinningIndependent.pdf` (section 0 above; Sec. 1 of the PDF is a glossary). For the paper ideas:
   `docs/notes/paper_ideas_sbi.pdf` (section 0b).
1. `CLAUDE.md`, then this file, then `docs/slices/006-repulsion-hold-out.md` (plan, rules, log, outcome draft), then `docs/slices/008-repulsion-unlabeled.md` (next slice, planned).
2. `docs/RESULTS.md`, entries 2026-11-26 (constant lr, constant_decay, schedule decision, T RMSE by range), 2026-11-27 (hold-out, stage 6) and 2026-12-02 (per spectrum).
3. `notebooks/slice_006_repulsion_hold_out.py` (re-run `runs/2026_11_26_hold_out/checks/evaluate.py` after new runs: sections 2, 4b, rules and 6b read its json).
4. `docs/IDEAS.md`, section "Towards WASP-39b with good error bars" (items 1–11).

## 5. Slice 006 files
- `source_jax/data.py`: `holdout={label, low, high}` (only with `split="grouped"`): removes the region from train/val/test before the scaler; `x_ood_val` (held-out rows of train + val),
  `x_ood_test` (of test); `Dataset.eval_splits()`; `holdout_mask`. `source_jax/run.py` writes `predictions_{val,test,ood_val,ood_test}.npz` and `n_eval`.
  Override from the shell: `--set 'data.holdout={"label":"planet_temp","low":2000,"high":1e9}'` (bash).
- `source_jax/train.py`: `lr_schedule` ∈ {cosine_restarts, constant, constant_decay}, `decay_frac`; `_ckpt_cfg` leaves defaults out (old checkpoints resume).
- `source_jax/eval/holdout.py`: `ensemble_stats` (rmse, median |err|, median σ_tot/stat/syst, pull std/mean/rms, bias, coverage, rank corr.), `growth_ratio(_robust)`,
  `val_factor_transfer`, `binned`, `nn_distance`, `region_rows`, `against_full_data`. Tests `tests_jax/test_eval_holdout.py`, `test_data.py` (holdout + end-to-end run on CPU).
- `runs/2026_11_26_constant_lr/` (constant lr scan, `checks/evaluate.py`), `runs/2026_11_26_lr_decay/` (constant_decay scan, `cos52`, stage 0; `checks/evaluate.py`, `checks/decide.py`
  → `out/checks/schedule.json`), `runs/2026_11_26_hold_out/` (`config.toml`, `queue12h.sh`, `queue_extra.sh`, `checks/evaluate.py` → `out/checks/hold_out.json` + `evaluate.log`,
  `checks/spread_factor.py` → `spread_factor.json`; env `HOLDOUT_OUT` points both the script and the notebook at another out dir, for dry runs only),
  `runs/2026_11_26_ntrain_wsd/` (config + Readme only: B was skipped).
- Notes: Section 12 "Away from the training data", `make_note_figures.py` (new block at the end → `res_holdout.png`, `numbers.json` key `holdout`); learning-rate paragraph and
  "What we do not know yet" updated; "What to remember" item 6.

## 6. Notes and slides
**Marco's wishes.** Slides: internal group talk, general introduction to uncertainty estimation (NLL and its origin, repulsive ensembles, the kinds of uncertainty with examples),
informal, like from a physicist and not a business deck, educational, need not be perfect. Notes: introduction first, then what we did and found; no story arc (dropout is only a
subsection-like part), intuitive explanations, captions that say how to read a figure, the pulls / coverage / ENCE box stays and has illustrations below it.
2026-11-26: "if the findings are not too important, don't waste many pages / slides" → the scan got one notes section (1.5 pages), one main slide and one backup slide.

- **Notes** `docs/notes/repulsive_ensembles.tex` (+ PDF, 32 pages, status 27 Nov). Part I introduction (toy problem), part II our networks; Section 11 = fewer training spectra,
  Section 12 = away from the training data (hold-out, new 2026-11-27, Fig. `res_holdout`), Section 13 = dropout. Build from `docs/notes`: `latexmk -pdf -auxdir=/tmp/repulsive_ensembles_aux repulsive_ensembles.tex`.
  Figures: `docs/notes/make_note_figures.py` -> `docs/notes/figures/` (CPU, ~10 s) plus `intro_*.png` of the slides. `res_ntrain` reads
  `runs/2026_11_26_ntrain_scan/out/checks/scan_summary.json` (from that run's `checks/evaluate.py`) and two `history.jsonl`; `res_ntrain_talk` is the same figure, smaller, for slide 49. `head_workflow`, `head_idea`, `head_budget` (extra σ network) are used by slides 45, 46 and 62; the notebook shows `head_workflow.png`.
- **Slides** `docs/slides/repulsive_ensembles/repulsive_ensembles.pptx` (72 slides since 2026-12-02: 56 main, 16 backup; hold-out slides 50–54 and 70–72 from `make_holdout_figures.py`, run it before `build_deck.js` if the notebook changes; Marco's PowerPoint edits of 2026-11-25 16:26 are ported into `build_deck.js`, his file:
  `~/.cache/pptx_build/backup/`). Order: `toy_models.py` (CPU, 10 min, writes the gitignored `assets/toy.npz`), `make_intro_figures.py` (needs pdflatex), `make_figures.py` (needs
  `dropout_pulls.npz` and `dropout_demo.npz` in `runs/2026_11_24_nodropout/out/checks/`, made by `checks/dropout_modes.py`, `checks/dropout_demo.py`), `docs/notes/make_note_figures.py`
  (the deck uses `forces_1d`, `check_*`, `res_ntrain_talk`, `head_workflow`, `head_idea`, `head_budget` and the notes' `numbers.json`), then `build_deck.js` (slide 64 reads `runs/2026_11_25_grouped_split/out/checks/grouped_seed{0,1,2}.json`):
  ```bash
  export PPTX_SKILL_DIR=$(ls -d ~/.claude/skills/synced/*/pptx) NODE_PATH=~/.cache/pptx_build/node_modules
  DECK_OUT=/tmp/deck.pptx node docs/slides/repulsive_ensembles/build_deck.js      # without DECK_OUT: overwrites the deck
  python3 $PPTX_SKILL_DIR/scripts/office/validate.py /tmp/deck.pptx                # system python3 (has defusedxml)
  ```
  Render: copy to the Windows temp folder, in PowerShell `New-Object -ComObject PowerPoint.Application` (or `GetActiveObject` if it runs), `Presentations.Open(file,-1,0,0)`,
  `SaveAs(pdf,32)`, `Close()`, release the COM objects, no `Quit()`; then `pdftoppm`. Last full render 2026-11-26 (all 64 slides converted; 45, 46, 62 looked at after adding them; earlier 44, 47, 48, 61 under the old numbering).
- Run all figure scripts from the repo root with `JAX_PLATFORMS=cpu PYTHONPATH=. ~/miniconda3/envs/exoplanets-jax/bin/python`, so that they do not disturb GPU runs.
- Text markup in `build_deck.js`: `[o:..]`, `[b:..]` … = color of the curve, `[i:..]` italic key statement, `[y:..]` yellow = the question of the talk, `note()` = grey box on a figure.
- **`build_deck.js` writes the whole deck.** If Marco edits the pptx by hand, a rebuild loses it: ask first. (Checked before the 2026-11-26 rebuild: pptx unchanged since its build, PowerPoint closed.)

**Open points in them**
- Slide 8 was changed by a parallel session (`dd49731`): "aleatoric" always means for this input x.
- The toy statements (repulsion at the data points / everywhere, β = 30) are one seed. "Compared at the training points, so little to repel" is a reading, marked as such.
- Notes and slides do not refer to the paper draft (Marco, 2026-11-26). Keep it so.
- Number of slides does not matter (Marco, 2026-11-26): the deck is his notes, from which he picks slides to show people, not a talk. So every slide must stand alone.
- Slide 49 / notes Fig. `res_ntrain` panel A is one seed (N = 1k, seed 0); the other panels are 3 seeds.

## 7. What we know (simulated, noise-free spectra)
- Everything of the previous handoff still holds (dropout made σ too wide; without dropout members calibrated; plain ensemble too wide, one factor per target fixes it
  on normal spectra; repulsion no gain on normal spectra; head slightly better; fewer spectra → over-confident members). See RESULTS and the slice 005 outcome.
- **New (slice 006):** cosine with restarts is the best schedule we have (constant lr does not converge; one decay trades NLL vs RMSE). 52 bins: NLL −0.29.
  **Off the training data a typical error bar is ≈ 2× too small for every target (hot) and ≈ 4× for T in the band gap (per spectrum, RESULTS 2026-12-02); a gap can hide a shared bias; repulsion on the training batch barely acts at all (σ_stat ×0.99–1.04 even on validation); a val-fitted factor makes it worse.**
  T RMSE over all spectra is a poor summary (set by T > 3000 K).

## 9. Files
- `runs/2026_11_24_nodropout/checks/`: `dropout_modes`, `kernel_spread` (write `out/checks/*.json`, needed by notebook, notes, slides), `evaluate`, `correlated_average`, `dropout_demo`.
- `runs/2026_11_25_lr_schedule/`: config, `queue.sh`, Readme with the full queue command, `checks/evaluate.py`.
- `runs/2026_11_25_grouped_split/`: config (`[data] split = "grouped"`), `queue.sh`, Readme, `checks/evaluate.py <seed>` (criteria A, B; writes `out/checks/grouped_seed<seed>.json`).
- `runs/2026_11_26_ntrain_scan/`: config, `jobs.sh` (job lists `JOBS` … `JOBS4` with the schedules per N, in queue order, each block commented with when and why it was added),
  `queue.sh`, Readme, `checks/evaluate.py` (rules S1, S2, R and the β = 1e2 follow-up, both arms; writes `out/checks/scan_summary.json`; skips missing runs).
  Run names: `n{1,3,10,30}k_seed*` (constant steps), `e123_n*k_seed*` (constant epochs), `*_loglik*` (repulsion).
- `docs/slides/slice_002_jax_runs.pptx` and its sources are an older deck (2026-11-24).

- `runs/2026_11_26_*` of slice 006: see section 5.

## Gotchas
- **Rebinning WASP-39b:** record bin order, edges and operator with any rebinned array. TauREx binners work in wavenumber (descending wavelength); the
  2025 TauREx files are very probably in that order (section 0). A range check must use the same contributing cells as the average.
- The `3.10` conda env has Spectres but not the Carlito font; run `docs/plans/make_binning_figures.py` with `exoplanets-jax` for figures and with `3.10`
  plus `--numbers-only` for the Spectres cross-check (separate JSON, so the main run does not drop it).
- **Run the JAX tests on CPU**: `JAX_PLATFORMS=cpu $JPY -m pytest tests_jax -o testpaths=tests_jax`. On the GPU (default device), `test_checkpoint_resume_equals_uninterrupted`
  and `test_eval_every_same_training_fewer_evaluations` compare weights bitwise and fail at random by 1 ulp (~6e-8), because GPU reductions are not deterministic. Checked
  2026-11-26: the checkpoint test also fails on GPU at `cd9a312` (before this session's `train.py` change); on CPU both pass every time. CLAUDE.md now says CPU.
- Naming: our notes and code use syst = aleatoric (members' σ), stat = spread (Bahl). The paper draft says aleatoric / epistemic, and once
  "epistemic (or model or systematic)" (`Writeup/LaTeX/main.tex:27`).
- **Comparing runs across N_train or schedules: check where the members were selected** (`meta.json` best epochs, val NLL history). With the stretched schedule, small-N members are
  picked at the lr peak and look more diverse for that reason (2026-11-26).
- With `train.eval_every > 1`, `history.jsonl` has one record per *evaluated* epoch (use the `epoch` field, not the line number). Train NLL of the other epochs is not stored.
- **zsh does not word-split** `$overrides` (a CPU smoke test silently trained full N with all overrides in one argument). `queue.sh` runs in bash, which splits; test override strings with `bash -c`.
- Several queues for one GPU: chain them with a waiter (`while kill -0 <pid>; do sleep 30; done; bash queue.sh ...`), not by starting a second `queue.sh`: its `pgrep` check runs only once
  at the start and can slip into the gap between two jobs of the first queue.
- **Loss spikes without dropout:** single members can spike for one epoch, mostly early, and recover. Not reproducible between runs of the same seed. Look at the history before trusting a
  run with a spike late in training.
- `train.log` starts with CUDA out-of-memory allocator lines: harmless.
- No LibreOffice here: the deck is checked by rendering it in Windows PowerPoint (recipe in section 6).
- **Do not rebuild the deck while it is open in PowerPoint** (check first; a saved open window overwrites the file). Rendering through COM: attach with
  `GetActiveObject`, open a copy windowless, close only that copy, **never `Quit()`**.
- `queue.sh` waits on `pgrep -f "source_jax.run --config <cfg>"`, which also matches a shell whose command line contains that text.
- **The PC loses power under GPU load** (Windows Kernel-Power 41, BugcheckCode 0): 3× on 2026-11-11 after 30–65 min at full load; 2026-11-25 20:08 after only ~8 min at the 409 W limit;
  then 9.7 h without a crash. Suspected PSU / 12VHPWR / thermals. No lower cap tried (`nvidia-smi -pl 300` in an admin PowerShell; Marco declined it on 2026-11-26).
  Checkpointing limits the loss to ≤ 5 epochs (`checkpoint_every`); the checkpoint is written atomically, and a truncated `history.jsonl` line is dropped on resume.
- Not every interruption is a crash: on 2026-11-12 02:29 a Windows Update restart shut WSL down cleanly. Diagnose with `journalctl --list-boots` / `journalctl -b -1` and Windows events via
  `powershell.exe -NoProfile -Command "Get-WinEvent -FilterHashtable @{LogName='System'; Id=41,6008,19; StartTime=(Get-Date).AddDays(-1)}"`. The WSL clock can be off from Windows by
  tens of minutes after a crash (event 6008 said 19:40, the run logs 20:08). Pause updates before overnight queues.
- A WSL restart clears `/tmp`.
- WSL intermittently blocks GPU access for **new** processes ("GPU access blocked by the operating system"); running jobs continue. `queue.sh` retries.
- `pkill -f <pattern>` also matches the invoking shell if the pattern appears in the command line; anchor with `^`.
- Float32 outputs differ between frameworks by up to ~3e-3 on nearly flat spectra (ill-conditioned normalization); compare in float64.
- `ensemble_3` shares 5 of 10 members' weights with `ensemble_2` (same seeds): not an independent reference.
- Old `ensemble_predictions.npz` member order = `os.listdir` order. Use `jax_repredict/` instead.
- Slicing pulls on the true value of the same target biases edge bins (conditions on noise); slice on another variable.
- Reports on runs with outlier members (mu β ≥ 1e4, mu_logs2 β = 1e5) show huge RMSE; look at per-member RMSE / the notebook's outlier section before reading the table.
- **Watchers: never `pgrep -f` for a pattern that appears in the watcher's own command line** (it matches itself and waits forever, 2026-11-26). Wait on a file
  (`until [ -f ... ]`, `grep -q "^saved to" train.log`) or on a PID (`while kill -0 <pid>`).
- `rm` inside `bash -c '...'` is blocked by a Claude Code safety check: write over the target or use paths without variables.
- `marimo check --fix` rewrites cell signatures (arguments sorted): edit cell bodies only and let it fix the signatures.
- Altair: a layered chart can only be faceted if all layers share the data: build the layers with `alt.Chart()` and pass `data=` to `alt.layer(...)`.
- Hold-out rules: the RMSE of T is dominated by T > 3000 K spectra; region-wise comparisons need median-based measures or the same spectra with a full-data model.
- **Off the data, never compare a bin average of the error with a bin average of σ** (σ is very uneven there): use per-spectrum pulls (w = median |pull| / 0.6745). If curves are needed, compare RMSE with RMS σ, not with the median σ.
- Reusing a notebook's data in a script: `spec_from_file_location(...)`, `exec_module`, then `_, defs = mod.app.run()` gives every non-underscore name (≈ 12 s for slice 006). vl_convert: `register_font_directory('/mnt/c/Windows/Fonts')` for Calibri.
- The exported notebook HTML puts all paragraphs of one `mo.md` inside `mo.vstack` into one paragraph (section 3 intro of slice 006 reads as one block); split into several `mo.md` if that matters.
- Notes build: `latexmk -pdf` in `docs/notes` leaves `.aux/.fls/.out/.toc/.fdb_latexmk` (not gitignored): run `latexmk -c` afterwards, or use `-auxdir=/tmp/...` as before.
