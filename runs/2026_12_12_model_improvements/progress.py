"""Progress of the slice 012 step 4 runs (or any runs given as arguments): one line per run from its history.jsonl and log.
Usage (any python 3):  python3 runs/2026_12_12_model_improvements/progress.py [name ...]   (names without "out_"; default: step 4 runs)
"""
import json
import sys
import time
from pathlib import Path

RUN = Path(__file__).resolve().parent
TARGET = {"long": 200000, "dec200": 250000}  # last step of each phase
names = sys.argv[1:] or ["long_st_s0", "long_st_s1", "long_stsp_s0", "dec200_st_s0", "dec200_st_s1", "dec200_stsp_s0"]

print(f"{'run':16s} {'step':>7s} {'of':>7s}  {'val NLL':>7s} {'R̄ val':>6s}  {'ms/step':>7s} {'ETA':>7s}  {'log age':>7s}  state")
for n in names:
    out = RUN / f"out_{n}"
    if not out.exists():
        print(f"{n:16s} not started")
        continue
    hist = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines() if line.strip()]
    log = RUN / f"out_{n}.log"
    age = (time.time() - log.stat().st_mtime) / 60 if log.exists() else float("nan")
    tail = log.read_text(errors="replace").strip().splitlines()[-1:] if log.exists() else []
    state = "finished" if (out / "meta.json").exists() else "evaluated" if (out / "eval" / "summary.json").exists() else ""
    if tail and "stopped after" in tail[0]:
        state = state or tail[0][:60]
    if tail and "Traceback" in log.read_text(errors="replace")[-5000:]:
        state = "CRASH? see " + log.name
    if not hist:
        print(f"{n:16s} {'(starting, no evaluation yet)':>40s}  log {age:5.1f} min  {state}")
        continue
    e = hist[-1]
    end = TARGET["dec200"] if n.startswith("dec200") else TARGET["long"] if n.startswith("long") else 100000  # other runs: 100k
    # speed from the last two evaluations (the first includes the compile)
    ms = 1000 * (hist[-1]["time_s"] - hist[-2]["time_s"]) / (hist[-1]["step"] - hist[-2]["step"]) if len(hist) > 1 else float("nan")
    eta = (end - e["step"]) * ms / 3.6e6
    rbar = sum(e["rmse_rel_prior"]) / len(e["rmse_rel_prior"])
    print(f"{n:16s} {e['step']:7d} {end:7d}  {e['nll_ensemble']:7.3f} {rbar:6.4f}  {ms:7.0f} {eta:6.1f}h  {age:5.1f}min  {state}")
