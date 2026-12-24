# Handoff index

**Start of a session:** run `git worktree list` and `git branch --show-current`, find the slice you work on below, work in *its* worktree and read
*its* handoff file. Recipes and gotchas for all slices: `docs/RUNBOOK.md`.

**End of a session:** rewrite (do not append to) `docs/handoff/<NNN>.md` of your slice, max. ~60 lines, with the sections
State · Read first · Where we stand · Next (each step with Marco's OK) · Questions for Marco · Gotchas. The history goes into the slice log
(`docs/slices/<NNN>-*.md`), general lessons into `docs/RUNBOOK.md`. Edit this index only for your own row and for "Marco's own to-do".
Since 2026-12-04; the old 570-line HANDOFF is in git history (last version at `835fa0d`).

## Active slices
| slice | worktree | branch | handoff | status |
|---|---|---|---|---|
| 006 hold-out test | (none; closed) | `slice-006-hold-out` (pushed) | [`handoff/006.md`](handoff/006.md) | **done** 2026-12-07 (Marco's review); `main` fast-forwarded to `a9f31ee` and pushed |
| 007 binning-independent plan | (none; closed) | `slice-007-binning-plan` (pushed) | [`handoff/007.md`](handoff/007.md) | **done** 2026-12-08 (Marco's OK); rebased onto `main`, merged |
| 008 repulsion at unlabeled points | (none; closed) | `slice-008-repulsion-unlabeled` (pushed) | [`handoff/008.md`](handoff/008.md) | **done** 2026-12-08 (Marco's OK); rebased onto 007, merged; report questions open |
| 009 Stage 0a follow-up | (none; closed) | `slice-009-stage0a-followup` (pushed) | [`handoff/009.md`](handoff/009.md) | **done** 2026-12-09 (Marco's OK); merged into `main` (fast-forward) and pushed |
| 010 Stage 0a evaluation notebook | (none; closed) | `slice-010-stage0a-eval` (pushed) | [`handoff/010.md`](handoff/010.md) | **done** 2026-12-09 (Marco's OK); merged into `main` (fast-forward) and pushed |
| 011 realistic generator | (none; closed; run outputs moved to the main checkout) | `slice-011-realistic-generator` | [`handoff/011.md`](handoff/011.md) | **done** 2026-12-11 (Marco's OK); merged into `main` (fast-forward) and pushed 2026-12-12 |
| 012 model improvements | (none; closed) | `slice-012-model-improvements` (pushed) | [`handoff/012.md`](handoff/012.md) | **done** 2026-12-14 (Marco's OK; A bar lowered, Set Transformer accepted); rebased onto `main`, merged (fast-forward) and pushed; outputs moved to the main checkout; σ question and MCMC floor → 014 (renumbered from 013) |
| 013 binning-independent evaluation | (none; closed) | `slice-013-binning-eval` (pushed) | [`handoff/013.md`](handoff/013.md) | **done** 2026-12-14 (Marco's OK); merged into `main` (fast-forward) and pushed; worktree removed; next: slice 014 |
| 014 lr and training | (none; closed) | `slice-014-lr-training` (pushed) | [`handoff/014.md`](handoff/014.md) | **done** 2026-12-15 (Marco's OK); merged into `main` (fast-forward) and pushed; outputs moved to the main checkout; worktree removed; next: slice 015 (noise), MCMC floor a to-do |
| 015 noise independent of the planet | (none; closed) | `slice-015-noise` | [`handoff/015.md`](handoff/015.md) | **done** 2026-12-16 (Marco's OK); merged into `main` (fast-forward) and pushed; outputs in the main checkout; worktree removed; next slice open |
| 016 project overview | (none; closed) | `slice-016-overview` | [`handoff/016.md`](handoff/016.md) | **done** 2026-12-16 (Marco's OK); merged into `main` (fast-forward) and pushed; next: slice 017 (PLATON) |
| 017 PLATON 7 | (none; closed) | `slice-017-platon` (pushed) | [`handoff/017.md`](handoff/017.md) | **done** 2026-12-21 (Marco's OK); rebased, merged into `main` (fast-forward) and pushed; outputs moved to the main checkout; worktree removed; next: slice 018 |
| 018 nine-gas database | `../Exoplanets_Marco_018` (D queue from `../Exoplanets_Marco_run018d`) | `slice-018-nine-gas-data` | `docs/handoff/018.md` **in that worktree** (not on `main` yet) | **in progress** (since 2026-12-21): all done except the last D set; **D queue running** again since 2026-12-24 21:31, `D_random_snapped` 49 / 100 on 2026-12-25 00:27, **one slot only** (five froze the PC, see RUNBOOK); next: analyze that set, finish the notebook and the Outcome |
| 019 nine-gas training | `../Exoplanets_Marco_019` (training from `../Exoplanets_Marco_run019`) | `slice-019-nine-gas-training` (from 018) | `docs/handoff/019.md` **in that worktree** | **in progress** (since 2026-12-23): three networks trained (300k seeds 0, 1; 75k seed 0); **plan B (seeds 2–4, ≈ 11.6 h of GPU) is started by a watcher when 018's D queue ends: do not start it by hand** (details in handoff 020); then freeze and final evaluation |
| 020 nine-gas precision | `../Exoplanets_Marco_020` | `slice-020-nine-gas-precision` (from 019) | `docs/handoff/020.md` **in that worktree** | **plan waits for Marco's review**; four tests on 019's networks, trainer fixes and running notes (Part III) done; no training started |
| (no slice) literature check | (none) | `literature-novelty-2026-12` (from `main`, not pushed) | `docs/handoff/020.md` in the 020 worktree | novelty of the paper ideas checked 2026-12-24, 11 summaries; to do: merge |
| (no slice) repo cleanup, agentic setup | main checkout | `main` (use a branch for larger changes) | [`handoff/cleanup.md`](handoff/cleanup.md) | next: list `runs/` for archiving; project settings postponed |

Since 2026-12-09 every slice up to 010 is in `main` (= `origin/main`); history is linear again (006 → 007 → 008). The main checkout is on `main`;
since 2026-12-14 also slices 012 and 013 are in `main`, and there is no other worktree. Backup tags of the pre-rebase tips: `backup/slice-007-pre-rebase`, `backup/slice-008-pre-rebase` (local; delete when no longer needed).
New slices branch from `main` in their own worktree (CLAUDE.md).


## Marco's own to-do
- **Sort `runs/` for archiving:** first round done 2026-12-21 (15.5 GB of 2025 checkpoints and logs → `D:\Exoplanets_archive`, see `handoff/cleanup.md`; `runs/` is now 40 GB).
  Next candidates if space gets tight: `ckpt/state_*.eqx` of finished JAX runs (3.7 GB, only for resuming or branching). D: holds the only copy: back it up to an external disk?
- Run `python3 /tmp/move_holoml_automode.py` (HoloML auto-mode settings; `handoff/cleanup.md`, Next 3).
- Slice 008 report questions (`handoff/008.md`): band result good enough for WASP-39b, or first a β scan with more seeds there? Third held-out region as the next slice?
- Review the plan `docs/plans/BinningIndependent.pdf` (007 closed without it; needed before Stage 1, not done in 009); Stage 0a explained in `notebooks/slice_007_stage0a_explained.py`.
- Slice 010 questions (`handoff/010.md`): member disagreement D as the out-of-range check for WASP-39b / Stage 1? TF32 fix in `train0a` (and retrain)?
- Slice 009 leftovers (IDEAS, binning section): the final R range for the binning-independent network.
- Push `main` (`1de3e61`, the 007 notebook PDF)?
- Found 2026-12-09 (IDEAS, Stage 1 prerequisites): our spectra are the public Ariel Big Challenge database; the per-spectrum R_p, R_⋆, M_p appear to be in its public files.
- Paper ideas `docs/notes/paper_ideas_sbi.pdf`: pick one (Claude suggested idea 1, after 006, idea 3 and the noise slice). Novelty not verified yet
  (web snippets only, 2026-12-01): before committing, download and summarize Hermans 2022 (arXiv:2110.06581), Delaunoy 2024 (2408.15136), DRO-NPE
  (2605.28516), Cobb 2019 (1905.10659), NEXONN (2611.23818), arXiv:2610.02245, Geffner 2023 (2209.14249) (the 007 literature check did some of these),
  and check the papers citing Vasist 2023 / Gebhard 2024.
