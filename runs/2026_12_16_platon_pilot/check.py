"""Step 9: checks of the pilot data set: complete, reproducible, distributions next to ABC and the slice 011 generator. Writes out/figures/pilot.png."""
import sys; from pathlib import Path; import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1]))
from source_jax.platon_sim import generate as Gn, store
a, meta = Gn.load(HERE / "out/data"); e = np.array(meta["edges_um"]); n = len(a["theta"])
print("spectra", n, "points", a["depth"].shape[1], "finite", np.isfinite(a["depth"]).all(), "positive", (a["depth"] > 0).all(), "planets", len(np.unique(a["planet"])), "T", a["theta"][:, 0].min().round(), a["theta"][:, 0].max().round())
rej = sum(meta["rejected"].values()); print(f"rejected {rej} ({rej / (n + rej):.2%}); all depths >= (Rp/Rs)^2:", (a["depth"].min(1) >= (a["rp"] * 7.1492e7 / a["rs"] / 6.957e8) ** 2 * (1 - 1e-5)).all())
if (HERE / "out/again").exists():
    b, _ = Gn.load(HERE / "out/again"); print("second run: inputs identical", all(np.array_equal(a[k], b[k]) for k in a if k != "depth"), "| depth max relative difference", np.abs(a["depth"] / b["depth"] - 1).max(), "| share of equal values", (a["depth"] == b["depth"]).mean().round(4))
z = np.load("data/abc/abc_level1.npz"); lam, w, T = z["lam"][0], z["width"][0], z["planet_temp_model"]; m = T <= 4000
p = store.rebin(e, a["depth"], lam - w / 2, lam + w / 2); abc = z["depth"][m]
import jax, jax.numpy as jnp
from source_jax.atmo import generator as G
g = G.make(); L, H = (jnp.broadcast_to(jnp.asarray(np.clip(x, .5, 7.8), jnp.float32), (5000, 52)) for x in (lam - w / 2, lam + w / 2))
toy = np.concatenate([np.asarray(G.simulate(jax.random.PRNGKey(k), g, L, H, jnp.ones((5000, 52), bool))["mu"]) for k in (0, 1)])
q = [.05, .25, .5, .75, .95]
for nm, f in (("mean depth (ppm)", lambda x: 1e6 * x.mean(1)), ("feature size (ppm)", lambda x: 1e6 * np.ptp(x, 1))):
    for s, x in (("PLATON pilot", p), ("ABC", abc), ("made-up 011", toy)): print(f"{nm:20s} {s:13s}", np.round(np.quantile(f(x), q), 1))
print("feature / mean depth, per bin median shape (relative to the spectrum mean), rms PLATON-ABC, 011-ABC:", *[np.sqrt(np.mean((np.median(x / x.mean(1, keepdims=True), 0) - np.median(abc / abc.mean(1, keepdims=True), 0)) ** 2)).round(5) for x in (p, toy)])
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), layout="constrained"); INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
for s, x, c in (("ABC", abc, INK), ("PLATON pilot", p, "#257de0"), ("made-up generator (011)", toy, "#f47230")):
    r = 100 * (x / x.mean(1, keepdims=True) - 1); ax[0].plot(lam, np.median(r, 0), color=c, lw=2, label=s)
    for u in (.1, .9): ax[0].plot(lam, np.quantile(r, u, axis=0), color=c, lw=1, ls="--")
    ax[1].hist(np.log10(1e6 * np.ptp(x, 1)), np.linspace(.5, 4.2, 60), density=True, histtype="step", color=c, lw=2, label=s)
ax[0].set_xscale("log"); ax[0].set_xticks([.5, .7, 1, 1.5, 2, 3, 4, 5, 7], ["0.5", "0.7", "1", "1.5", "2", "3", "4", "5", "7"]); ax[0].minorticks_off()
ax[0].set(xlabel="wavelength (µm)", ylabel="depth relative to the spectrum mean (%)", title="Typical shape: median (solid), 10 % and 90 % (dashed)"); ax[1].set(xlabel="log10 of the feature size (ppm)", ylabel="density", title="How large are the features?")
for x in ax: x.grid(color=GRID, lw=.6); x.legend(frameon=False); x.spines[["top", "right"]].set_visible(False)
(HERE / "out/figures").mkdir(exist_ok=True); fig.savefig(HERE / "out/figures/pilot.png", dpi=110)
