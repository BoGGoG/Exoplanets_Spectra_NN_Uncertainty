# Handoff: repo cleanup and agentic setup (no slice)
_Rewritten 2026-12-04 (cleanup session, main checkout, branch `slice-008-repulsion-unlabeled`). Not a slice: housekeeping across slices._

## State
- Nothing running from this work. Commits (Marco's OK): `dd62659` (handoff split into index + `docs/handoff/<NNN>.md` + `docs/RUNBOOK.md`) and the
  commit of this handoff (old notebooks to `notebooks/legacy/`, PDF commit rule in CLAUDE.md). Not pushed.
- Done 2026-12-04: killed the stale wait loop of the 007 worktree; removed worktrees `run008`, `run008b`; deleted branches `v2-refactor-repulsive`
  (= `main`), `fix_dropping_first_spectral_bin` (merged), `backup/slice-008-pre-rebase` (each pre-rebase commit has its rebased counterpart).
- Old Jupyter notebooks moved to `notebooks/legacy/` with outputs kept; their relative paths `../` → `../../` in code cells only (JSON otherwise
  byte-identical, new paths checked to resolve). `WASP39b.ipynb` uses repo-root paths, unchanged. RESULTS and `docs/plans/predict_wasp39b.py` still name
  the old path `notebooks/WASP39b_rebinning.ipynb` (history / 007 file; left alone).

## Archive (2026-12-21, Marco's OK)
- Moved to `/mnt/d/Exoplanets_archive` (same paths as in the repo, 8,222 files, 15.5 GB, checksums compared, list in `SHA256SUMS`), originals deleted:
  `runs/2025_08_27/out/final`, `runs/2025_09_17_Tonly/out/final`, `runs/2025_09_23_QNN_02/out`, `runs/2025_09_24_QNN_03/out`, `lightning_logs/`.
- Not needed by the notebooks. `runs/2025_09_17_Tonly/config_T.ini` (`use_pretrained`) points into it: copy that folder back before retraining. The only models of QNN_02 are there.
- All final ensembles stay in `runs/`. pip and uv caches cleared.

## Next (each step with Marco's OK)
1. **Item 11, disk:** list every `runs/<dir>` with its size and what still reads it (code, notebooks, figure scripts in both worktrees; e.g. the
   slice 007 `predict_wasp39b.py` reads the 2025 ensembles; the paper figures came from `2025_08_27` or `2025_09_10`, unknown which). Then Marco decides
   what moves to an external disk / archive outside the repo. **Nothing is deleted.** Also `lightning_logs/` (1.7 GB), `NeurIPS-2020-...-Supplemental/`
   (68 MB), `figures/` at the root. `runs/` is 43 GB; largest: `2025_08_27` 9.2 G, `2025_09_10` 5.8 G, `2026_11_26_ntrain_scan` 5.5 G, `2025_09_17_Tonly` 3.8 G.
   (A first attempt at the listing failed on shell quoting in zsh: put the loop in a script file and run it with bash.)
2. **Project `.claude/settings.json`** (postponed by Marco): `permissions.ask` for `git commit / push / merge / rebase / branch -D / worktree remove`;
   SessionStart hook printing worktrees, branch, running `source_jax` / queue processes, GPU memory. Plus an auto-mode description of this repo in
   `.claude/settings.local.json` (Claude may not edit auto-mode settings: Marco writes it; draft the text for him).
3. **Marco to run himself:** `python3 /tmp/move_holoml_automode.py` (moves the HoloML auto-mode block from `~/.claude/settings.json` into
   `HoloML/Vaidya_AdS/.claude/settings.local.json`, with a backup). `/tmp` is cleared by a WSL restart; if it is gone, ask Claude to recreate it.
4. After 007 is merged: shrink `docs/STATE.md` to one screen (summary + slice table; dated bullets go to the slice logs). Not before: shared docs only get
   appended entries while slices run in parallel.
5. Slice statuses (need Marco's OK): 002 → done (superseded by 005), 004 → dropped (draft stale).

## Decided by Marco (2026-12-04)
- Item 12 (merge the six `runs/*/checks/evaluate.py` into `source_jax/eval/`): **keep as is.**
- Built PDFs / decks stay tracked, committed only at milestones (rule in CLAUDE.md).
- Agentic ideas not yet discussed: global `~/.claude/CLAUDE.md` loads ~10 KB of marimo instructions into every session (a `marimo-notebook` skill
  exists); project skills `/new-slice`, `/start-queue`, `/end-session`; `/fewer-permission-prompts`.
