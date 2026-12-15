"""
Evaluate a Deep Sets ensemble trained on the ballpark generator (slice 011, step 3). No exact posterior: accuracy and calibration against the
true theta, per test set.

    JAX_PLATFORMS=cpu PYTHONPATH=. $JPY -m source_jax.atmo.evaluate --out runs/<run>/out_<name> [--which ensemble.eqx] [--small]
        [--sets F,...]   (only these sets, added to an existing evaluation; D flag threshold taken from it)

Run on the CPU (slice 010: TF32 / GPU predictions differ). Writes OUT/eval/summary.json and OUT/eval/arrays.npz (per spectrum: member
outputs in standardized units mu [M, B, 6], L [M, B, 6, 6], theta, n_bins, exposure; keys ``<set>__<field>``).

Test sets (theta, nuisance and noise from the generator; seeds fixed here, the same for every run):
  A        5000 random layouts from the training distribution (R log-uniform in [0.5, 100], 0.5-7.8 um)
  ariel    5000 spectra on the Ariel 52 bins
  merged   the ariel spectra with neighbouring bins merged in pairs (y' = B y, sigma'^2 = B diag(sigma^2) B^T): 26 bins, same theta
  C        finer than training: R log-uniform in [150, 300], 2000
  C2       beyond: R log-uniform in [300, 1000], 2000
  F        5000 layouts of set A's distribution that cover the whole 0.5-7.8 um range without holes (no dropped bins, no gap) and have
           >= 35 bins (layouts.full_layout, rejection; slice 012). Compare with A: the same model on informative full-range layouts
  A_n, ariel_n, F_n   (slice 015) the layouts, theta and planets of A, ariel, F (same seeds) with the generator's noise = "independent"
           (sigma independent of the planet); only the noise differs from the set without "_n"
  A_b, ariel_b, F_b   (slice 015) the same with noise = "broad" (ABC shapes with a random smooth tilt, per-spectrum jitter)
  S        bin-number scan: regular full-range layouts (log-spaced edges) with 1 ... 1200 bins; the same 500 theta and nuisance at every
           bin number (same jax key, so the same draws), fresh noise
Metrics per set (ensemble = moment-matched Gaussian of the equal-weight member mixture; z = standardized by the prior moments):
  rmse_rel_prior   RMSE of the ensemble mean per parameter / prior sd (1 = no better than the prior mean)
  nll              mean Gaussian NLL of the true z (without (d/2) log 2 pi)
  cov68, cov95     1D central-interval coverage per parameter (|theta - mean| <= 1 / 1.96 sd); curve: coverage at LEVELS
  chi2_cov68/95    joint coverage (chi^2 with 6 degrees of freedom)
  strata           per parameter, the TRUE values in thirds of the prior range (T: by quantile): cov68, mean pull (theta - mean) / sd.
                   Information only: an exact posterior also fails here (shrinkage to the prior mean; Bayesian intervals have nominal coverage
                   on average over theta, not at fixed theta).
  strata_pred      the same with the PREDICTED value (ensemble mean) in thirds: a function of the data, so an exact posterior has nominal
                   coverage and zero mean pull in every third. Lowest third of a log X = "the network says small": the upper-limit check.
  D                member disagreement (slice 010): rms Mahalanobis distance of the member means from the ensemble mean under the average
                   member covariance; flag threshold = 95 % quantile on set A (on A_n / A_b for a model trained with noise = "independent" / "broad"); frac_flagged; Spearman correlation of D with the error
                   (|z - mean|_2 in standardized units)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import numpy as np
from scipy import stats

from ..binning.layouts import full_layout, merge_pairs, random_layout
from . import generator as G
from .train import LAM_RANGE, load, mixture_z, nll_z, predict_z, simulate_layouts

SEEDS = dict(A=201, ariel=202, C=203, C2=204, S=205, F=206)
S_N_BINS = (1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200, 300, 500, 800, 1200)
LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.683, 0.7, 0.8, 0.9, 0.954, 0.99])
CHI2_Q = {"68.3": stats.chi2.ppf(0.683, 6), "95.4": stats.chi2.ppf(0.954, 6)}


def predict_set(models, d, m0, s0):
    n_pad = d["LO"].shape[1]
    chunk = int(max(16, min(512, 512 * 256 // n_pad)))
    mu, L = predict_z(models, d["LO"], d["HI"], d["y"], d["sigma"], d["M"], chunk=chunk)
    return dict(mu=mu, L=L, theta=d["theta"], n_bins=d["M"].sum(1), z=(d["theta"] - m0) / s0, m0=m0, s0=s0)


def metrics(r: dict, flag: float | None = None) -> tuple[dict, dict]:
    """(summary, per-spectrum arrays) of one predicted set."""
    mu, L, z = r["mu"], r["L"], r["z"]
    covs = L @ np.swapaxes(L, -1, -2)
    mm, mc = mixture_z(mu, L)
    sd = np.sqrt(np.einsum("bii->bi", mc))
    pull = (z - mm) / sd
    u = stats.norm.cdf(pull)
    central = np.abs(2 * u - 1)  # smallest central level that contains the truth
    diff = z - mm
    chi2 = np.einsum("bi,bij,bj->b", diff, np.linalg.inv(mc), diff)
    dev = mu - mm
    D = np.sqrt(np.einsum("mbi,bij,mbj->b", dev, np.linalg.inv(covs.mean(0)), dev) / mu.shape[0])
    err = np.sqrt(np.sum(diff**2, 1))
    th = r["theta"]
    strata, strata_pred = {}, {}
    th_hat = r["m0"] + r["s0"] * mm  # predicted theta (ensemble mean)
    rng_lo = np.concatenate([[np.quantile(th[:, 0], 0.0)], G.LOGX_RANGES[:, 0]])
    rng_hi = np.concatenate([[np.quantile(th[:, 0], 1.0)], G.LOGX_RANGES[:, 1]])
    for j, name in enumerate(G.PARAM_NAMES):
        if j == 0:  # T: thirds by quantile (empirical prior)
            edges = np.quantile(th[:, 0], [0, 1 / 3, 2 / 3, 1])
        else:
            edges = np.linspace(rng_lo[j], rng_hi[j], 4)
        for out, val in ((strata, th[:, j]), (strata_pred, th_hat[:, j])):
            k = np.clip(np.searchsorted(edges, val, side="right") - 1, 0, 2)
            out[name] = [dict(lo=float(edges[i]), hi=float(edges[i + 1]), n=int(np.sum(k == i)),
                              cov68=float(np.mean(np.abs(pull[k == i, j]) <= 1.0)) if np.any(k == i) else float("nan"),
                              pull_mean=float(np.mean(pull[k == i, j])) if np.any(k == i) else float("nan"),
                              rmse_rel_prior=float(np.sqrt(np.mean(diff[k == i, j] ** 2))) if np.any(k == i) else float("nan"))
                         for i in range(3)]
    summ = dict(
        n=int(z.shape[0]),
        n_bins_median=float(np.median(r["n_bins"])),
        rmse_rel_prior=[float(v) for v in np.sqrt(np.mean(diff**2, 0))],
        nll=float(np.mean(nll_z(z, mm, mc))),
        nll_members=[float(np.mean(nll_z(z, mu[k], covs[k]))) for k in range(mu.shape[0])],
        rmse_rel_prior_members=[[float(v) for v in np.sqrt(np.mean((z - mu[k]) ** 2, 0))] for k in range(mu.shape[0])],
        cov68=[float(v) for v in np.mean(np.abs(pull) <= 1.0, 0)],
        cov95=[float(v) for v in np.mean(np.abs(pull) <= 1.96, 0)],
        curve=dict(levels=LEVELS.tolist(), coverage=[[float(np.mean(central[:, j] <= p)) for p in LEVELS] for j in range(z.shape[1])]),
        chi2_cov={k: float(np.mean(chi2 <= q)) for k, q in CHI2_Q.items()},
        pull_mean=[float(v) for v in pull.mean(0)],
        sd_rel_prior_median=[float(v) for v in np.median(sd, 0)],
        strata=strata,
        strata_pred=strata_pred,
        D_median=float(np.median(D)),
        D_err_spearman=float(stats.spearmanr(D, err).statistic),
    )
    if flag is not None:
        summ["D_frac_flagged"] = float(np.mean(D > flag))
    arrays = dict(mu=mu.astype(np.float32), L=L.astype(np.float32), theta=th, n_bins=r["n_bins"], D=D)
    return summ, arrays


def merge_set(d: dict) -> dict:
    """The Ariel spectra with neighbouring bins merged in pairs (same theta, noise propagated)."""
    lo, hi = G.ariel_layout()
    lo2, hi2, B = merge_pairs(lo, hi)
    n = lo.size
    y2 = d["y"][:, :n] @ B.T
    s2 = np.sqrt((d["sigma"][:, :n] ** 2) @ (B**2).T)
    b, n2 = y2.shape[0], lo2.size
    n_pad = int(np.ceil(n2 / 32) * 32)
    LO = np.full((b, n_pad), G.LAM_MIN); HI = np.full((b, n_pad), G.LAM_MIN + 1.0); M = np.zeros((b, n_pad), bool)
    Y = np.zeros((b, n_pad)); S = np.ones((b, n_pad))
    LO[:, :n2], HI[:, :n2], M[:, :n2], Y[:, :n2], S[:, :n2] = lo2, hi2, True, y2, s2
    return dict(LO=LO, HI=HI, M=M, y=Y, sigma=S, theta=d["theta"])


def build_sets(gen: G.Gen, small: bool = False, only: tuple[str, ...] | None = None):
    """Test-set spectra (host numpy). small: 10x fewer spectra (smoke test). only: these sets (each set has its own seeds, so a subset is
    identical to the same sets of a full build); "merged" needs "ariel" (built along)."""
    f = 10 if small else 1
    want = (lambda k: True) if only is None else (lambda k: k in only or (k == "ariel" and "merged" in only))
    sets = {}
    if want("A"):
        rng = np.random.default_rng(SEEDS["A"])
        sets["A"] = simulate_layouts(gen, [random_layout(rng, r_range=(0.5, 100.0), lam_range=LAM_RANGE) for _ in range(5000 // f)],
                                     jax.random.PRNGKey(SEEDS["A"]))
    if want("ariel"):
        sets["ariel"] = simulate_layouts(gen, [G.ariel_layout()] * (5000 // f), jax.random.PRNGKey(SEEDS["ariel"]))
    if want("merged"):
        sets["merged"] = merge_set(sets["ariel"])
    for name, rr in (("C", (150.0, 300.0)), ("C2", (300.0, 1000.0))):
        if want(name):
            rng = np.random.default_rng(SEEDS[name])
            sets[name] = simulate_layouts(gen, [random_layout(rng, r_range=rr, lam_range=LAM_RANGE) for _ in range(2000 // f)],
                                          jax.random.PRNGKey(SEEDS[name]))
    for nb in S_N_BINS:
        if want(f"S{nb}"):
            e = np.exp(np.linspace(np.log(G.LAM_MIN), np.log(G.LAM_MAX), nb + 1))
            e[0], e[-1] = G.LAM_MIN, G.LAM_MAX
            lay = (e[:-1].copy(), e[1:].copy())
            # one chunk for all 500 spectra: the same key gives the same theta and nuisance at every bin number
            sets[f"S{nb}"] = simulate_layouts(gen, [lay] * (500 // f), jax.random.PRNGKey(SEEDS["S"]), chunk=500 // f)
    if want("F"):
        rng = np.random.default_rng(SEEDS["F"])
        sets["F"] = simulate_layouts(gen, [full_layout(rng, r_range=(0.5, 100.0), lam_range=LAM_RANGE) for _ in range(5000 // f)],
                                     jax.random.PRNGKey(SEEDS["F"]))
    # slice 015: the same layouts and keys (so the same theta and planets) with planet-independent noise (_n: ABC shapes, _b: broad shapes)
    for suf, mode in (("_n", "independent"), ("_b", "broad")):
        if want("A" + suf):
            rng = np.random.default_rng(SEEDS["A"])
            sets["A" + suf] = simulate_layouts(gen, [random_layout(rng, r_range=(0.5, 100.0), lam_range=LAM_RANGE) for _ in range(5000 // f)],
                                               jax.random.PRNGKey(SEEDS["A"]), noise=mode)
        if want("ariel" + suf):
            sets["ariel" + suf] = simulate_layouts(gen, [G.ariel_layout()] * (5000 // f), jax.random.PRNGKey(SEEDS["ariel"]), noise=mode)
        if want("F" + suf):
            rng = np.random.default_rng(SEEDS["F"])
            sets["F" + suf] = simulate_layouts(gen, [full_layout(rng, r_range=(0.5, 100.0), lam_range=LAM_RANGE) for _ in range(5000 // f)],
                                               jax.random.PRNGKey(SEEDS["F"]), noise=mode)
    if only is not None:
        sets = {k: v for k, v in sets.items() if k in only}
    return sets


def evaluate(out: Path, which: str = "ensemble.eqx", small: bool = False, log=print, only: tuple[str, ...] | None = None):
    """All test sets, or (only) the given sets added to the existing evaluation files (other sets and the D flag threshold kept)."""
    models, scfg, tcfg = load(out, which)
    meta = json.loads((out / "meta.json").read_text())
    m0, s0 = np.array(meta["prior_mean"]), np.array(meta["prior_sd"])
    ev = out / "eval"
    stem = "" if which == "ensemble.eqx" else Path(which).stem + "_"
    f_summ, f_arr = ev / f"{stem}summary{'_small' if small else ''}.json", ev / f"{stem}arrays{'_small' if small else ''}.npz"
    gen = G.make()
    if scfg.encoder == "flat":  # a fixed-binning model (the Ariel 52 bins) runs only on the Ariel set; the D flag threshold from it
        only = None if only is None else tuple(k for k in only if k == "ariel")
        sets = build_sets(gen, small, ("ariel",)) if only is None else build_sets(gen, small, only)
    else:
        sets = build_sets(gen, small, only)
    preds = {k: predict_set(models, d, m0, s0) for k, d in sets.items()}
    if only is None:
        ref = {"independent": "A_n", "broad": "A_b"}.get(getattr(tcfg, "noise", "scale_height"), "A")
        summ_A, arr_A = metrics(preds[ref if ref in preds else "ariel"])
        flag = float(np.quantile(arr_A["D"], 0.95))
        summary, arrays = dict(which=which, backend=jax.default_backend(), small=small, D_flag=flag, D_flag_set=ref, sets={}), {}
    else:
        summary = json.loads(f_summ.read_text())
        flag = summary["D_flag"]
        with np.load(f_arr) as z:
            arrays = {k: z[k] for k in z.files}
    for k, r in preds.items():
        s_, a_ = metrics(r, flag)
        summary["sets"][k] = s_
        arrays.update({f"{k}__{f}": v for f, v in a_.items()})
        log(f"{k:7s} n_bins {s_['n_bins_median']:6.0f}  nll {s_['nll']:+.3f}  rmse/prior sd {np.round(s_['rmse_rel_prior'], 3).tolist()}  "
            f"cov68 {np.round(s_['cov68'], 3).tolist()}  flagged {s_['D_frac_flagged']:.3f}")
    ev.mkdir(exist_ok=True)
    f_summ.write_text(json.dumps(summary, indent=1))
    np.savez_compressed(f_arr, **arrays)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--which", default="ensemble.eqx")
    p.add_argument("--small", action="store_true", help="10x fewer test spectra (smoke test)")
    p.add_argument("--sets", default="", help="comma-separated: only these sets, added to the existing evaluation")
    a = p.parse_args(argv)
    evaluate(Path(a.out), a.which, a.small, only=tuple(a.sets.split(",")) if a.sets else None)


if __name__ == "__main__":
    main()
