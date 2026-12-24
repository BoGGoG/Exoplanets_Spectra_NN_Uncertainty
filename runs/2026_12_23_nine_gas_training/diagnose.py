"""Slice 019: where are the predictions off, and why? Development data only: validation planets, never the sealed test sets.

    JAX_PLATFORMS=cpu PYTHONPATH=. $JPY <this file> val|outliers|<set names ...> --run out/<run> [--n 2000]

val         the 10,000 fixed validation spectra: adds the feature S/N (noise-free spectrum, offset removed), bins and noise -> <run>/diag_val.npz
outliers    confident misses on them, with new noise (needs dev.npz of evaluate_dev.py) -> <run>/outliers.npz
<set names> twins of the test sets A-C: same recipe (testsets.py: instruments, binning, 10 / 30 / 100 ppm), but the first n VALIDATION planets and other
            seeds for layouts and noise -> <run>/twin_<set>.npz. Needs no unsealing of the test planets.

Ensembles: mean and sd of the mixture; the loss and the quantile of the truth (pit) are those of the mixture itself."""
import argparse
from functools import partial
from pathlib import Path

import jax
import numpy as np

from source_jax.platon_sim import batches as B
from source_jax.platon_sim import density, loader
from source_jax.platon_sim import testsets as S
from source_jax.platon_sim import train as T

LAYOUT_SEED, NOISE_SEED = 28_019, 29_019            # not those of the test sets (8018, 9018)


def signal_to_noise(clean, sigma):
    """Feature S/N of one spectrum: chi of the noise-free spectrum against the best flat line (the rule of the retrievals)."""
    w = sigma**-2.0
    return np.sqrt((w * (clean - (w * clean).sum() / w.sum()) ** 2).sum())


def val(run, models, config, _):
    t = config["train"]
    db, noise = B.Database.load(t["val_data"], t["n_val"]), B.NoiseConfig(**config["noise"])
    lay = B.Layouts.draw(db.edges, t["n_val"], (T.VAL_SEED, B.LAYOUT_STREAM))
    sn, level, span = (np.empty(t["n_val"]) for _ in range(3))
    for b in B.fixed_set(db, t["n_val"], T.VAL_SEED, noise, t["classes"]):
        r = b["rows"]
        ia, ib = np.zeros((2, *b["mask"].shape), np.int32)
        for i, j in enumerate(r):
            k = slice(lay.start[j], lay.start[j + 1])
            ia[i, :lay.n[j]], ib[i, :lay.n[j]] = lay.ia[k], lay.ib[k]
        clean = loader.bin_cpu(db.packed, db.offset, db.step, r, db.edges, ia, ib, lay.n[r])
        for i in np.flatnonzero(b["real"]):
            m = b["mask"][i]
            lo, hi, s = (b[k][i][m].astype(float) for k in ("lo", "hi", "sigma"))
            sn[r[i]] = signal_to_noise(clean[i][m].astype(float), s)
            level[r[i]] = np.exp(np.mean(np.log(s / S.sigma(lo, hi, 1.0))))
            span[r[i]] = np.log(hi.max() / lo.min())
    np.savez(run / "diag_val.npz", sn=sn, level=level, span=span)
    print("S/N quantiles", np.quantile(sn, (0.05, 0.25, 0.5, 0.75, 0.95)).round(2))


def outliers(run, models, config, n, limit=4.0, draws=200):
    """Detected parameters more than ``limit`` network sd off on the validation spectra: the same planet, bins and sigma with new noise, and without noise."""
    t = config["train"]
    db, dev = B.Database.load(t["val_data"], t["n_val"]), np.load(run / "dev.npz")
    mean, sd = density.moments(dev["val_mu"], dev["val_L"])
    pull = (dev["val_z"] - mean) / sd
    spec, par = np.nonzero((sd < 0.3) & (np.abs(pull) > limit))
    if not len(spec):                                                                        # nothing to look at: empty columns
        np.savez(run / "outliers.npz", spectrum=spec, parameter=par, **{k: np.empty(0) for k in ("z", "mu", "sd", "pull", "again", "mu_clean", "sd_clean", "pull_new_median")})
        return print(f"no detected parameter is off by more than {limit:g} sd")
    where = {}
    for b in B.fixed_set(db, t["n_val"], T.VAL_SEED, B.NoiseConfig(**config["noise"]), t["classes"]):
        where |= {int(b["rows"][i]): (b, i) for i in np.flatnonzero(b["real"]) if b["rows"][i] in spec}
    edges32, rng, new = db.edges.astype(np.float32), np.random.default_rng(30_019), {}
    for j in np.unique(spec):
        b, i = where[int(j)]
        m = b["mask"][i]
        lo, hi, s = (b[k][i][m] for k in ("lo", "hi", "sigma"))
        ia, ib = (np.abs(edges32[None] - x[:, None]).argmin(1)[None] for x in (lo, hi))
        clean = loader.bin_cpu(db.packed, db.offset, db.step, np.array([j]), db.edges, ia, ib, np.array([m.sum()]))[0]
        top = -(-int(m.sum()) // 128) * 128
        f = dict(lo=np.ones((25, top), np.float32), hi=np.full((25, top), 2, np.float32), y=np.zeros((25, top), np.float32), sigma=np.ones((25, top), np.float32), mask=np.zeros((25, top), bool))
        for k, v in dict(lo=lo, hi=hi, sigma=s, mask=True).items():
            f[k][:, :m.sum()] = v
        parts = []
        for c in range(draws // 25):
            f["y"][:, :m.sum()] = clean + s * rng.standard_normal((25, m.sum())) * (0 if c == 0 else 1)      # the first block: no noise
            parts.append(density.moments(*T._apply(models, *(f[k] for k in T.ARRAYS[:5]))))
        new[j] = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    mu2, sd2 = (np.stack([new[j][q][:, k] for j, k in zip(spec, par)]) for q in (0, 1))
    z = dev["val_z"][spec, par]
    p2 = (z[:, None] - mu2) / sd2
    again = ((np.abs(p2[:, 25:]) > 3) & (sd2[:, 25:] < 0.3)).mean(1)                        # confident and wrong again
    np.savez(run / "outliers.npz", spectrum=spec, parameter=par, z=z, mu=mean[spec, par], sd=sd[spec, par], pull=pull[spec, par], again=again,
             mu_clean=mu2[:, 0], sd_clean=sd2[:, 0], pull_new_median=np.median(p2[:, 25:], 1))
    for q in np.argsort(-again):
        print(f"{spec[q]:5d} {dev['names'][par[q]]:9s} pull {pull[spec[q], par[q]]:+6.1f}  wrong again in {again[q]:4.0%} of new noise draws, median pull {np.median(p2[q, 25:]):+.1f}; "
              f"no noise: pull {p2[q, 0]:+.1f}, sd {sd2[q, 0]:.2f}")


def twin(name, run, models, config, n):
    o = config["outputs"]
    db = B.Database.load(config["train"]["val_data"], n)
    packed = (db.packed, db.offset, db.step)
    if name in ("A_random_snapped", "B_random_exact"):
        lay = S.random_layouts(n, seed=LAYOUT_SEED)
        lay = S.snapped(db.edges, lay) if name[0] == "A" else lay
        y, stream = S.bin_each(db.edges, packed, lay), "random"
    else:
        lo, hi = S.instrument_bins(S.instrument_sets()[name[2:]])
        lay, y, stream = [(lo, hi)] * n, list(S.bin_fixed(db.edges, packed, lo, hi)), name
    size = np.array([len(a) for a, _ in lay])
    eps = np.split(S.noise_z(stream, size, NOISE_SEED), np.cumsum(size)[:-1])
    z, out = db.z(np.arange(n)), dict(z=db.z(np.arange(n)), n_bins=size)
    order = np.argsort(size, kind="stable")
    for level in S.LEVELS_PPM:
        M = config["train"]["n_members"]
        mu, L, sn = np.empty((M, n, 10)), np.empty((M, n, 10, 10)), np.empty(n)
        for a in range(0, n, 40):
            r = order[a:a + 40]
            r = np.concatenate([r, np.full(40 - len(r), r[0])])
            top = -(-int(size[r].max()) // 64) * 64  # few shapes to compile
            f = dict(lo=np.ones((40, top), np.float32), hi=np.full((40, top), 2, np.float32), y=np.zeros((40, top), np.float32), sigma=np.ones((40, top), np.float32), mask=np.zeros((40, top), bool))
            for i, j in enumerate(r):
                m, (lo, hi) = size[j], lay[j]
                s = S.sigma(lo, hi, level)
                for k, v in dict(lo=lo, hi=hi, y=y[j] + s * eps[j], sigma=s, mask=True).items():
                    f[k][i, :m] = v
                sn[j] = signal_to_noise(y[j], s)
            m, c = T._apply(models, *(f[k] for k in T.ARRAYS[:5]))
            mu[:, r], L[:, r] = np.asarray(m), np.asarray(c)
        mean, sd = density.moments(mu, L)
        out |= {f"mu_{level:g}": mean, f"sd_{level:g}": sd, f"pit_{level:g}": density.pit(mu, L, z), f"sn_{level:g}": sn, f"nll_{level:g}": -density.log_prob(mu, L, z)}
    np.savez(run / f"twin_{name}.npz", names=o["names"], **out)
    print(name, f"{np.median(size):.0f} bins", " ".join(f"{lv:g} ppm: {out[f'nll_{lv:g}'].mean():+.2f}" for lv in S.LEVELS_PPM), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", nargs="+")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--n", type=int, default=2000)
    a = p.parse_args()
    if jax.default_backend() != "cpu":
        raise SystemExit("run with JAX_PLATFORMS=cpu: the GPU is for the training")
    m, c = T.load(a.run)
    for w in a.what:
        {"val": val, "outliers": outliers}.get(w, partial(twin, w))(a.run, m, c, a.n)
