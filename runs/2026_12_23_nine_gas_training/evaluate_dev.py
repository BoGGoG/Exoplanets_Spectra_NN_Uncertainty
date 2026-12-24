"""Slice 019: predictions of a run on the DEVELOPMENT data only (R6): the 10,000 fixed validation spectra and the three D sets used for planning.
Never reads A-C or D_random_snapped (sealed until the network is frozen).

    JAX_PLATFORMS=cpu PYTHONPATH=. $JPY <this file> out/<run> [...]        CPU, about 1 min per run

Weights: ensemble.eqx, or best_ema.eqx while the run is going on. Writes <run>/dev.npz: everything in prior-sd units z = (u - 1/2) sqrt(12)."""
import json
import sys
from pathlib import Path

import numpy as np

from source_jax.platon_sim import batches as B
from source_jax.platon_sim import density
from source_jax.platon_sim import train as T

RETRIEVALS = Path(__file__).resolve().parents[1] / "2026_12_22_nine_gas_retrievals/out"
D_SETS = ("D_ariel", "D_nirspec_prism", "D_soss_g395h_lrs")


def validation(models, config):
    t = config["train"]
    db = B.Database.load(t["val_data"], t["n_val"])
    micro = B.fixed_set(db, t["n_val"], T.VAL_SEED, B.NoiseConfig(**config["noise"]), t["classes"])
    n = t["n_val"]
    mu, L = T.predict(models, micro, n)
    z, bins, shaped = np.empty((n, mu.shape[-1])), np.empty(n, int), np.empty(n, bool)
    for b in micro:
        r = b["real"]
        z[b["rows"][r]], bins[b["rows"][r]], shaped[b["rows"][r]] = b["z"][r], b["mask"][r].sum(1), b["shaped"][r]
    return dict(val_mu=mu, val_L=L, val_z=z, val_bins=bins, val_shaped=shaped, val_nll=-density.log_prob(mu, L, z))


def against_retrievals(models, config, name):
    """Network and retrieval on the same 100 spectra (30 ppm)."""
    o = config["outputs"]
    low, high, d = np.array(o["low"]), np.array(o["high"]), len(o["names"])
    to_z = lambda x: ((x - low) / (high - low) - 0.5) * np.sqrt(12)  # noqa: E731
    files = [np.load(RETRIEVALS / name / f"planet{i}_live250_seed0.npz") for i in range(100)]
    if any(list(f["names"][:d]) != o["names"] or float(f["level_ppm"]) != 30 for f in files):
        raise ValueError(f"{name}: other parameters or noise level")
    lo, hi, y, s = (np.stack([f[k] for f in files]).astype(np.float32) for k in ("lo", "hi", "y", "sigma"))
    mu, L = (np.concatenate(p, 1) for p in zip(*(tuple(np.asarray(v, float) for v in T._apply(models, *(a[i:i + 20] for a in (lo, hi, y, s)), np.ones_like(lo[i:i + 20], bool)))
                                                 for i in range(0, 100, 20))))
    r_mean, r_sd, r_q, lnq = np.empty((100, d)), np.empty((100, d)), np.empty((100, 5, d)), np.empty(100)
    for i, f in enumerate(files):
        x, w = to_z(f["samples"][:, :d]), f["weights"] / f["weights"].sum()
        r_mean[i] = w @ x
        r_sd[i] = np.sqrt(w @ (x - r_mean[i]) ** 2)
        for k in range(d):
            j = np.argsort(x[:, k])
            r_q[i, :, k] = np.interp((0.05, 0.16, 0.5, 0.84, 0.95), np.cumsum(w[j]) - 0.5 * w[j], x[j, k])
        lnq[i] = w @ density.log_prob(np.repeat(mu[:, i:i + 1], len(x), 1), np.repeat(L[:, i:i + 1], len(x), 1), x)
    return {f"{name}_{k}": v for k, v in dict(mu=mu, L=L, z=to_z(np.stack([f["truth"][:d] for f in files])), r_mean=r_mean, r_sd=r_sd, r_q=r_q, lnq=lnq,
                                              visible=np.array([bool(f["visible"]) for f in files]), sn=np.array([float(f["sn"]) for f in files])).items()}


def main(run):
    run = Path(run)
    which = "ensemble.eqx" if (run / "ensemble.eqx").exists() else "best_ema.eqx"
    models, config = T.load(run, which)
    out = validation(models, config)
    combined = (run / "members.json").exists()                  # separately trained networks: compare each with its own training log
    sources = [run.parent / m for m in json.loads((run / "members.json").read_text())] if combined else [run]
    scores = -density.log_prob_members(out["val_mu"], out["val_L"], out["val_z"]).mean(1) if combined else [out["val_nll"].mean()]
    print(f"{run.name} {which}: nll_val {out['val_nll'].mean():.4f}")
    for source, score in zip(sources, scores, strict=True):
        logged = [json.loads(x) for x in (source / "history.jsonl").read_text().splitlines()]
        logged = [r for r in logged if "val" in r]                 # the last record of an aborted try has no scores
        best = min(r["val_ema"]["nll"] for r in logged) if which == "best_ema.eqx" else min(min(r[k]["nll"] for r in logged) for k in ("val", "val_ema"))
        print(f"  {source.name}: {score:.4f}, in the training log {best:.4f}")
        if abs(score - best) > 0.01:
            raise RuntimeError("not the score of the training log")
    for name in D_SETS:
        out |= against_retrievals(models, config, name)
    np.savez(run / "dev.npz", names=config["outputs"]["names"], low=config["outputs"]["low"], high=config["outputs"]["high"], weights=which, step=logged[-1]["step"], **out)


if __name__ == "__main__":
    for r in sys.argv[1:]:
        main(r)
