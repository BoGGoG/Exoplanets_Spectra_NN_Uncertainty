"""Slice 018, step 8: test set D, the inputs of the PLATON retrievals (and of the network on the same planets). Run from the repo root (CPU is enough, a few min):
    python runs/2026_12_22_nine_gas_test_sets/make_d.py [--n 100] [--only SOURCE ...]
For each source set (Marco, 2026-12-22: C_ariel, C_nirspec_prism, C_soss_g395h_lrs, A_random_snapped) the first n planets, recomputed at **full resolution**
(R = 20,000, the forward model of the retrieval) and binned exactly on the same edges (lo, hi). sigma and the noise draw z are the source set's, so
y = y_clean + sigma * z differs from the source set only by the storage resolution (R = 5,000: up to 3 sigma in single bins of deep spectra, Marco chose
full resolution for D so network and retrieval get identical y made exactly by the forward model). Writes out/D_<source without the prefix>/{data.npz, meta.json}."""
import argparse
import datetime
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]
from source_jax.platon_sim import forward as F, generate as G, retrieval, store, testsets as T  # noqa: E402

HERE = Path(__file__).resolve().parent
SOURCES = ("C_ariel", "C_nirspec_prism", "C_soss_g395h_lrs", "A_random_snapped")
a = argparse.ArgumentParser()
a.add_argument("--n", type=int, default=100)
a.add_argument("--only", nargs="*")
a = a.parse_args()
git = lambda *c: subprocess.run(["git", "-C", str(ROOT), *c], capture_output=True, text=True).stdout.strip()  # noqa: E731
dmeta = json.loads((ROOT / "runs/2026_12_21_nine_gas_database/out/test/meta.json").read_text())
cfg = G.Config(**dmeta["config"])
atm = cfg.atmosphere()
K = len(atm.gases)
summary = {}
for source in SOURCES:
    if a.only and source not in a.only:
        continue
    d, smeta = T.read(HERE / "out" / source, pad=False)
    n_bins = d["n"][: a.n]
    start = np.concatenate([[0], np.cumsum(d["n"])])
    lo = [d["lo"][start[i]:start[i + 1]] for i in range(a.n)]
    hi = [d["hi"][start[i]:start[i + 1]] for i in range(a.n)]
    z = d["z"][: start[a.n]]
    truth = np.column_stack([d["theta"], d["rp"], d["mp"], d["rs"]])[: a.n]
    planets = {k: d[k][: a.n] for k in T.PLANET_KEYS}
    assert (d["index"][: a.n] == np.arange(a.n)).all()           # row i = planet i of the database test set, as in A-C
    y_clean, last = [], None
    for i in range(a.n):
        rng = (lo[i].min(), hi[i].max())
        if rng != last:                                     # the C sets need one model, set A one per planet
            model, edges = retrieval.full_resolution(atm, *rng)
            last = rng
        full = np.asarray(F.depths(model, truth[i, :1], truth[i:i + 1, 1:1 + K], *truth[i:i + 1, 1 + K:].T, cfg.t_star)[0], float)
        y_clean.append(store.rebin(edges, full, lo[i], hi[i])[0])
    sig = T.sigma(np.concatenate(lo), np.concatenate(hi), 30.0)
    diff = np.abs(np.concatenate(y_clean) - d["y_clean"][: start[a.n]]) / sig
    name = "D_" + source.split("_", 1)[1]
    meta = {k: v for k, v in smeta.items() if k not in ("name", "n_spectra", "n_bins", "levels_ppm", "created", "commit", "dirty")} | dict(
        kind="D", source_set=source, n_planets=a.n, binning="full resolution (R = 20,000, unbinned forward model), exact edges (store.rebin)",
        noise="sigma rule and z of the source set (z = its first bins)", commit=git("rev-parse", "HEAD"),
        dirty=bool(git("status", "--porcelain", "--", "source_jax", "runs/2026_12_22_nine_gas_test_sets")),
        created=datetime.datetime.now().isoformat(timespec="seconds"))
    T.write(HERE / "out", name, planets, np.arange(a.n), lo, hi, y_clean, z, meta)
    summary[name] = dict(source=source, planets=a.n, bins=int(n_bins.sum()), diff_to_source_sigma30=dict(
        median=float(np.median(diff)), q99=float(np.quantile(diff, .99)), max=float(diff.max())))
    print(name, summary[name], flush=True)
old = json.loads((HERE / "out/summary.json").read_text())
(HERE / "out/summary.json").write_text(json.dumps(old | summary, indent=1))
