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
| 007 binning-independent plan | `../Exoplanets_Marco_007` | `slice-007-binning-plan` | [`handoff/007.md`](handoff/007.md) | Stage 0a **not passed**; explainer notebook done; Outcome written 2026-12-08; **closing waits for Marco's OK**, then rebase onto `main` and close (handoff/007.md, Next) |
| 009 Stage 0a follow-up | (not created) | (none yet) | (none yet; plan in `docs/slices/009-stage0a-followup.md`) | **planned** 2026-12-08: why 0a learns slowly, then a revised 0a; starts from `main` after 007 is closed |
| 008 repulsion at unlabeled points | main checkout `Exoplanets_Marco/` | `slice-008-repulsion-unlabeled` | [`handoff/008.md`](handoff/008.md) | runs and write-up done 2026-12-07 (hot Apt 5e1 and band A 3e3 help; the place matters); waiting for 007, then rebase and close with OK |
| (no slice) repo cleanup, agentic setup | main checkout | `slice-008-repulsion-unlabeled` | [`handoff/cleanup.md`](handoff/cleanup.md) | next: list `runs/` for archiving; project settings postponed |

Since 2026-12-07 `main` = `origin/main` = `a9f31ee` (006 closed). 007 (… `96beb9b` + the plan-review commit) and 008 still sit on the old 006 tip `db1deae`: rebase 007 onto `main`,
then 008 onto 007, and close in that order, each step with Marco's OK (see `handoff/006.md` for the expected conflicts).
Pushed: `main`, `slice-006-hold-out`, `slice-008-repulsion-unlabeled` (008's latest commits not yet).

**Slice 007 (2026-12-08, end of session):** handoff now in the new format (`handoff/007.md`); this index on the 007 branch was copied from the 008 branch and only the 007 / 009 rows and this paragraph changed, so the later rebase of 008 onto 007 conflicts only there.

## Marco's own to-do
- Run `python3 /tmp/move_holoml_automode.py` (HoloML auto-mode settings; `handoff/cleanup.md`, Next 3).
- Slice 008 is written up (report, notes section 13): decide on 007 (close or merge as is) so 008 can close; open report questions in `handoff/008.md`.
- Slice 007: OK to close (and review the plan PDF `docs/plans/BinningIndependent.pdf` before or after); Stage 0a explained in `notebooks/slice_007_stage0a_explained.html` (007 worktree).
- Open since 2026-12-02: who generated our 105,887 spectra, and do the per-spectrum R_p, R_⋆, M_p still exist? (Slice 007, Stage 1.)
- Paper ideas `docs/notes/paper_ideas_sbi.pdf`: pick one (Claude suggested idea 1, after 006, idea 3 and the noise slice). Novelty not verified yet
  (web snippets only, 2026-12-01): before committing, download and summarize Hermans 2022 (arXiv:2110.06581), Delaunoy 2024 (2408.15136), DRO-NPE
  (2605.28516), Cobb 2019 (1905.10659), NEXONN (2611.23818), arXiv:2610.02245, Geffner 2023 (2209.14249) (the 007 literature check did some of these),
  and check the papers citing Vasist 2023 / Gebhard 2024.
