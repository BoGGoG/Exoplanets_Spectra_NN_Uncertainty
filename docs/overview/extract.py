"""Extract the small tables behind notebooks/slice_016_overview.py from the (gitignored) run folders.

Run from the repo root (CPU, seconds):
    ~/miniconda3/envs/exoplanets-jax/bin/python docs/overview/extract.py

Writes docs/overview/data/runs.csv (tracked), so the notebook works without the run outputs.
"""
import json
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[2]
# run outputs live in the main checkout; a worktree finds them there
MAIN = REPO if (REPO / "runs/2026_12_12_model_improvements/out_dec200_st_s0").exists() else REPO.parent / "Exoplanets_Marco"
OUT = Path(__file__).resolve().parent / "data"

# run folder -> slice
FOLDERS = {
    "2026_11_11_jax_single": "002", "2026_11_11_jax_ensemble": "002",
    "2026_11_24_nodropout": "005", "2026_11_25_grouped_split": "005", "2026_11_25_lr_schedule": "005", "2026_11_26_ntrain_scan": "005",
    "2026_11_26_constant_lr": "006", "2026_11_26_lr_decay": "006", "2026_11_26_hold_out": "006",
    "2026_12_03_stage0a": "007", "2026_12_02_repulsion_unlabeled": "008",
    "2026_12_08_stage0a_long": "009", "2026_12_08_stage0a_lr": "009", "2026_12_08_stage0a_restarts": "009",
    "2026_12_08_stage0a_steps12": "009", "2026_12_09_stage0a_pool": "009",
    "2026_12_09_atmo_deepsets": "011", "2026_12_12_model_improvements": "012",
    "2026_12_14_warm_restart": "014", "2026_12_14_constant_lr": "014", "2026_12_14_batch_size": "014",
    "2026_12_15_noise_independent": "015", "2026_12_15_noise_broad": "015",
}


def run_kind(folder: str, path: str, config: dict) -> str:
    """complete | stopped (crashed, diverged, first tries) | probe (speed test) | continuation (starts from a trained parent)."""
    if any(word in path for word in ("_crashed", "died", "diverged", "v0_first", "v1_first", "broken")):
        return "stopped"
    if "probe" in path:
        return "probe"
    if config.get("branch_from") or folder in ("2026_12_14_warm_restart", "2026_12_14_constant_lr"):
        return "continuation"
    return "complete"


def read_history(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:  # truncated or empty line of a crashed run
            continue
    return rows


def logged_seconds(clock: list) -> float:
    """Training time from the cumulative clock of the history; a resumed run restarts the clock, so add up the segments."""
    total, previous = 0.0, 0.0
    for t in clock:
        if t is None:
            continue
        if t < previous:
            total += previous
        previous = t
    return total + previous


def all_runs() -> pl.DataFrame:
    rows = []
    for folder, slice_id in FOLDERS.items():
        base = MAIN / "runs" / folder
        for hist_path in sorted(base.rglob("history.jsonl")):
            run_dir = hist_path.parent
            name = str(run_dir.relative_to(base))
            if "out_code" in name:  # code snapshots
                continue
            meta_path = run_dir / "meta.json"
            meta = json.loads(meta_path.read_text()) if meta_path.exists() and meta_path.stat().st_size else {}
            config = meta.get("train_cfg") or meta.get("train_config") or {}
            history = read_history(hist_path)
            logged = logged_seconds([h.get("time_s", h.get("time")) for h in history])
            seconds = meta.get("train_seconds") or meta.get("train_time_s")
            # runs without meta.json: 10 members (slice 002), 5 (binning runs), as in their configs
            members = config.get("n_members") or (10 if slice_id == "002" else 5)
            if folder == "2026_11_11_jax_single":
                members = 1
            rows.append({
                "slice": slice_id, "folder": folder, "run": name, "kind": run_kind(folder, name, config), "networks": members,
                "hours": round(max(seconds or 0.0, logged) / 3600, 3), "hours_meta": None if seconds is None else round(seconds / 3600, 3),
                "hours_logged": round(logged / 3600, 3),
                "end": datetime.fromtimestamp(hist_path.stat().st_mtime).isoformat(timespec="minutes"),
            })
    return pl.DataFrame(rows, infer_schema_length=None)


def busy_hours(runs: pl.DataFrame) -> float:
    """Union of the run intervals [end - hours, end]: how long the GPU was in use (runs in parallel counted once)."""
    spans = sorted((datetime.fromisoformat(e) - timedelta(hours=h), datetime.fromisoformat(e)) for e, h in runs.select("end", "hours").iter_rows())
    total, current_end = 0.0, None
    for start, end in spans:
        if current_end is None or start > current_end:
            total += (end - start).total_seconds()
            current_end = end
        elif end > current_end:
            total += (end - current_end).total_seconds()
            current_end = end
    return total / 3600


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    runs = all_runs()
    runs.write_csv(OUT / "runs.csv")
    with pl.Config(tbl_rows=60, tbl_cols=20, fmt_str_lengths=60):
        print(runs.group_by("slice", "kind").agg(pl.len().alias("runs"), pl.sum("networks"), pl.sum("hours")).sort("slice", "kind"))
    print(f"sum of run times {runs['hours'].sum():.1f} h, GPU in use {busy_hours(runs):.1f} h (parallel runs counted once)")
