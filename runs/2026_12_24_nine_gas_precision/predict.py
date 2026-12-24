"""Slice 020, before any run: predictions for the tests in why.py. CPU, development data only. Saves to out/.

    JAX_PLATFORMS=cpu PYTHONPATH=. $JPY <this file> noise:<D set> | seen:<first row> | seen:val

noise:<set>  the 100 retrieval planets of a D set (Ariel, PRISM, SOSS + G395H + LRS; never the sealed D_random_snapped), same bins and sigma, DRAWS new noise draws
seen:<row>   10,000 TRAINING planets from this row on, with the layouts and noise of the validation spectra (same seeds): all networks know rows < 75,000,
             only the 300k networks know the later ones; seen:val = the validation spectra themselves, unknown to all"""
import json
import sys
from pathlib import Path

import jax
import numpy as np

from source_jax.platon_sim import batches as B
from source_jax.platon_sim import density
from source_jax.platon_sim import train as T

HERE = Path(__file__).resolve().parent
RUNS, OUT = HERE.parent, HERE / "out"
NETS = ("gauss_n300k_s0", "gauss_n300k_s1", "gauss_n75k_s0")
D_SETS = ("D_ariel", "D_nirspec_prism", "D_soss_g395h_lrs")
DRAWS, N = 24, 10_000


def nets():
    return {n: T.load(RUNS / "2026_12_23_nine_gas_training/out" / n) for n in NETS}


def noise(name):
    if name not in D_SETS:
        raise SystemExit(f"{name} is not development data")
    f = [np.load(RUNS / f"2026_12_22_nine_gas_retrievals/out/{name}/planet{i}_live250_seed0.npz") for i in range(100)]
    lo, hi, clean, s = (np.stack([x[k] for x in f]).astype(np.float32) for k in ("lo", "hi", "clean", "sigma"))
    rng = np.random.default_rng(20_001)
    ys = [clean + s * rng.standard_normal(s.shape, np.float32) for _ in range(DRAWS)]
    out = {}
    for n, (m, _) in nets().items():
        mean, sd = np.empty((2, DRAWS, 100, 10))
        for k, y in enumerate(ys):
            for a in range(0, 100, 25):
                q = slice(a, a + 25)
                mean[k, q], sd[k, q] = density.moments(*T._apply(m, lo[q], hi[q], y[q], s[q], np.ones_like(y[q], bool)))
        out |= {f"{n}_mu": mean, f"{n}_sd": sd}
    np.savez(OUT / f"noise_{name}.npz", **out)


def rows_of_training_set(first):
    path = RUNS / "2026_12_21_nine_gas_database/out/train"
    val = B.Database.load(path.parent / "val", 1)
    parts, at = [], 0
    for f in sorted(path.glob("shard_*.npz")):
        with np.load(f) as z:
            size = len(z["theta"])
            a, b = max(first - at, 0), min(first + N - at, size)
            if a < b:
                parts.append({k: z[k][a:b] for k in ("depth", "offset", "step", "theta")})
        at += size
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    assert len(d["theta"]) == N
    return B.Database(d["depth"], d["offset"], d["step"], d["theta"], val.edges, val.names, val.low, val.high, {})


def seen(first):
    db = B.Database.load(RUNS / "2026_12_21_nine_gas_database/out/val", N) if first == "val" else rows_of_training_set(int(first))
    out = {}
    for n, (m, c) in nets().items():
        t = c["train"]
        micro = B.fixed_set(db, N, T.VAL_SEED, B.NoiseConfig(**c["noise"]), t["classes"], workers=4) if not out else micro   # noqa: F821  (same recipe for all networks)
        mu, L = T.predict(m, micro, N)
        out[n] = -density.log_prob(mu, L, db.z(np.arange(N)))
    sn = np.empty(N)
    for b in micro:                                # S/N of the noisy spectrum's features: chi^2 against the best flat line minus its expectation
        w = np.where(b["mask"], b["sigma"].astype(float) ** -2, 0)
        mean = (w * b["y"]).sum(1) / w.sum(1)
        chi2 = (w * (b["y"] - mean[:, None]) ** 2).sum(1) - (b["mask"].sum(1) - 1)
        sn[b["rows"][b["real"]]] = np.sqrt(np.maximum(chi2, 0))[b["real"]]
    np.savez(OUT / f"seen_{first}.npz", sn_noisy=sn, **out)


if __name__ == "__main__":
    if jax.default_backend() != "cpu":
        raise SystemExit("run with JAX_PLATFORMS=cpu: the GPU is taken")
    what, arg = sys.argv[1].split(":")
    dict(noise=noise, seen=seen)[what](arg)
    print("done", sys.argv[1])
