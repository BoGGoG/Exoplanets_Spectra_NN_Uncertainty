"""Slice 018, step 8: fixed test sets A-C from the database's test set (CPU only). Run from the repo root:
    python runs/2026_12_22_nine_gas_test_sets/make.py [--only NAME ...]
Writes out/<set>/{data.npz, meta.json} and out/summary.json. Recipe: source_jax/platon_sim/testsets.py and the Readme."""
import argparse
import datetime
import inspect
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from source_jax.binning.layouts import mixed_layout  # noqa: E402
from source_jax.platon_sim import generate as G, testsets as T  # noqa: E402

HERE = Path(__file__).resolve().parent
TEST = ROOT / "runs/2026_12_21_nine_gas_database/out/test"

a = argparse.ArgumentParser()
a.add_argument("--only", nargs="*")
a = a.parse_args()

git = lambda *c: subprocess.run(["git", "-C", str(ROOT), *c], capture_output=True, text=True).stdout.strip()  # noqa: E731
data, dmeta = G.load(TEST, unpack=False)
edges = np.array(dmeta["edges_um"])
packed = (data["depth"], data["offset"], data["step"])
n = len(data["theta"])
index = np.arange(n)
base = dict(source=str(TEST.relative_to(ROOT)), source_config=dmeta["config"], param_names=dmeta["param_names"],
            sigma_rule="sigma = L * sqrt(R_bin / 100), R_bin = (lo + hi) / 2 / (hi - lo); y = y_clean + sigma * z",
            noise_seed=T.NOISE_SEED, commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain", "--", "source_jax")),
            created=datetime.datetime.now().isoformat(timespec="seconds"), numpy=np.__version__)
want = lambda name: not a.only or name in a.only  # noqa: E731
summary = {}

if want("A_random_snapped") or want("B_random_exact"):
    t = time.time()
    lay = T.random_layouts(n)
    defaults = {k: v.default for k, v in inspect.signature(mixed_layout).parameters.items() if k != "rng"}
    z = T.noise_z("random", [len(lo) for lo, _ in lay])      # shared by A and B
    rec = dict(layout="mixed_layout with its defaults (the training recipe)", mixed_layout_defaults=defaults, layout_seed=T.LAYOUT_SEED,
               layout_rng="np.random.default_rng([layout_seed, planet index])", noise_name="random (z shared by A and B)")
    snap = T.snapped(edges, lay)
    for name, layouts, how in (("A_random_snapped", snap, "edges moved to the nearest stored edge (loader.snap), as in training"),
                               ("B_random_exact", lay, "exact edges, store.rebin (stored cells split by the fraction in the bin)")):
        if want(name):
            t = time.time()
            y = T.bin_each(edges, packed, layouts)
            T.write(HERE / "out", name, data, index, [l for l, _ in layouts], [h for _, h in layouts], y, z, base | rec | dict(kind=name[0], binning=how))
            summary[name] = dict(bins=int(sum(len(l) for l, _ in layouts)), seconds=round(time.time() - t, 1))
            print(name, summary[name], flush=True)

for key, names in T.instrument_sets().items():
    name = f"C_{key}"
    if not want(name):
        continue
    t = time.time()
    lo, hi = T.instrument_bins(names)
    y = T.bin_fixed(edges, packed, lo, hi)
    z = T.noise_z(name, [len(lo)] * n)
    T.write(HERE / "out", name, data, index, [lo] * n, [hi] * n, list(y), z,
            base | dict(kind="C", instruments=list(names), r_cap=T.R_CAP, ariel_capped=False, binning="exact edges, store.rebin", noise_name=name))
    summary[name] = dict(bins_per_spectrum=len(lo), seconds=round(time.time() - t, 1))
    print(name, summary[name], flush=True)

(HERE / "out").mkdir(exist_ok=True)
old = json.loads((HERE / "out/summary.json").read_text()) if (HERE / "out/summary.json").exists() else {}
(HERE / "out/summary.json").write_text(json.dumps(old | summary, indent=1))
