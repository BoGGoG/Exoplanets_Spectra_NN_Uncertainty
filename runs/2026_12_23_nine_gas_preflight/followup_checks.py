"""Slice 019, follow-up review points 1 and 2 (2026-12-23). CPU, < 1 min, no training.
1. layout shares that reach the loss under three ways to fill a step of 512 spectra (micro-batch sizes are an illustration, the real ones come from the probe)
2. capped against uncapped NLL on saved predictions of slice 012 (its own test sets)
    JAX_PLATFORMS=cpu PYTHONPATH=. $JPY <this file>"""
import json
from pathlib import Path

import numpy as np

from source_jax.platon_sim import loader, testsets

RUNS = Path(__file__).resolve().parents[1]
MAIN = RUNS.parents[1] / "Exoplanets_Marco/runs"
edges = np.array(json.loads((RUNS / "2026_12_21_nine_gas_database/out/val/meta.json").read_text())["edges_um"])
rng = np.random.default_rng(0)
n = np.array([len(loader.snap(edges, a, b)[0]) for a, b in testsets.random_layouts(20000, seed=55019)])
top = np.array([64, 128, 256, 512, n.max()])
g = np.searchsorted(top, n)
p = np.bincount(g, minlength=len(top)) / len(n)
B = np.array([256, 128, 64, 16, 4])                                    # micro-batch per length class
fmt = lambda v: "  ".join(f"{100 * x:6.2f}" for x in v)                # noqa: E731
print(f"1. longest of {len(n)} layouts: {n.max()} bins; above 1440: {(n > 1440).sum()}")
print("   share of the examples (%) per length class, bins up to", top.tolist(), "; illustrative micro-batches", B.tolist())
print("   mixed_layout (wanted)                          ", fmt(p))
print("   classes picked equally often                   ", fmt(B / B.sum()))
print("   classes picked by their share (AtmoPool.choose)", fmt(p * B / (p * B).sum()))
count, steps = np.zeros(len(top)), 200
for _ in range(steps):
    drawn = rng.integers(0, len(n), 512)
    used = np.concatenate([m for k in range(len(top)) for m in np.array_split(drawn[g[drawn] == k], max(1, -(-(g[drawn] == k).sum() // B[k])))])
    assert np.array_equal(np.sort(used), np.sort(drawn))
    count += np.bincount(g[used], minlength=len(top))
q = count / count.sum()
z = (q - p) / np.sqrt(p * (1 - p) / count.sum())
print(f"   512 drawn first, then split ({steps} steps)        ", fmt(q), "  deviation in standard errors", np.round(z, 1).tolist())
zc = np.sort(np.array([64, 4]) / 68)[::-1]
print(f"   the reviewer's example, 64 and 4: {zc[0]:.1%} / {zc[1]:.1%}")

print("2. slice 012 Set Transformer, 5 members, mean NLL per member (no constant): uncapped, capped at q = 50")
f = np.load(MAIN / "2026_12_12_model_improvements/out_dec200_st_s0/eval/arrays.npz")
meta = json.loads((MAIN / "2026_12_12_model_improvements/out_dec200_st_s0/meta.json").read_text())
m0, s0 = np.array(meta["prior_mean"]), np.array(meta["prior_sd"])
for s in ("A", "ariel", "C2"):
    mu, L, t = f[f"{s}__mu"].astype(float), f[f"{s}__L"].astype(float), (f[f"{s}__theta"] - m0) / s0
    v = np.linalg.solve(L, (t - mu)[..., None])[..., 0]
    Q, ld = (v**2).sum(-1), np.log(np.diagonal(L, axis1=-2, axis2=-1)).sum(-1)
    cap = np.where(Q > 50, 50 * (1 + np.log(np.maximum(Q, 50) / 50)), Q)
    a, b = 0.5 * Q + ld, 0.5 * cap + ld
    print(f"   {s:6s} {a.mean():+.4f}  {b.mean():+.4f}  difference {(a - b).mean():.4f}, largest single spectrum {(a - b).max():.1f}; q > 50 for {(Q > 50).mean():.3%}; "
          f"sd of the NLL over spectra {a.mean(0).std():.2f}")
