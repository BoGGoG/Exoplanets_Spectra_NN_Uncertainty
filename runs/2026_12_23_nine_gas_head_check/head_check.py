"""Slice 019: which posterior shapes must the network's head represent? CPU only, no training.

Uses the finished PLATON retrievals of slice 018, set D (dynesty, 13 parameters, 30 ppm). The posterior density at every sample is
p = L * prior / Z, so for any density q:  KL(p || q) = <ln p> - <ln q>  in nats per spectrum. Estimates, not exact values or floors (corrected
2026-12-23): Z is estimated by the sampler, the samples are finite, and q is fitted to a part of them.
Families, fitted to one random half of the samples and scored on the other (two folds; so finite samples make the loss too large, not too small):
  gauss_theta   one Gaussian in theta (the head of slices 011-015)
  gauss_probit  one Gaussian in u = Phi^-1((theta - low) / (high - low)) (respects the prior bounds)
  gauss_ratio   as gauss_probit, but R_p and M_p replaced by ln(R_p / R_s), ln(M_p / R_s) (the ridge). Does NOT respect the limits of R_p and M_p:
                8-9 % of its mass is outside (runs/2026_12_23_nine_gas_preflight)
  mixK_ratio    K Gaussians, full covariance, same coordinates
Moment-matching is the KL-optimal Gaussian, so for one Gaussian the fit estimates what ideal training would converge to.
    nice python runs/2026_12_23_nine_gas_head_check/head_check.py"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import ndtri
from scipy.stats import multivariate_normal
from sklearn.mixture import GaussianMixture

HERE = Path(__file__).parent
D = HERE.parent / "2026_12_22_nine_gas_retrievals/out"
LOW = np.array([300.0, *[-9.0] * 9, 0.1, 0.01, 0.5])
HIGH = np.array([3000.0, *[-3.0] * 9, 2.0, 5.0, 2.0])
SETS = ("D_ariel", "D_nirspec_prism", "D_soss_g395h_lrs")


def coords(th, kind):
    """(x, ln |dx / dtheta|)"""
    z = (th - LOW) / (HIGH - LOW)
    if kind == "theta":
        return z, np.full(len(th), -np.log(HIGH - LOW).sum())
    u = ndtri(np.clip(z, 1e-7, 1 - 1e-7))
    lj = -np.log(HIGH - LOW) + 0.5 * u**2 + 0.5 * np.log(2 * np.pi)
    if kind == "ratio":
        rp, mp, rs = th[:, 10:].T
        u = u.copy()
        u[:, 10], u[:, 11] = np.log(rp / rs), np.log(mp / rs)
        lj[:, 10], lj[:, 11] = -np.log(rp), -np.log(mp)
    return u, lj.sum(1)


def one(f):
    r = np.load(f)
    th, w, logl, logz = r["samples"], r["weights"], r["logl"], float(r["logz"])
    keep = w > w.max() * 1e-8
    th, w, logl = th[keep], w[keep] / w[keep].sum(), logl[keep]
    logp = logl - logz - np.log(HIGH - LOW).sum()
    rng = np.random.default_rng(int(r["planet"]))
    fold = rng.random(len(th)) < 0.5
    loss = {}
    for name, kind, k in (("gauss_theta", "theta", 1), ("gauss_probit", "probit", 1), ("gauss_ratio", "ratio", 1), ("mix3_ratio", "ratio", 3),
                          ("mix6_ratio", "ratio", 6)):
        x, lj = coords(th, kind)
        v = []
        for a in (fold, ~fold):
            b, wa = ~a, w[a] / w[a].sum()
            if k == 1:
                m = wa @ x[a]
                c = (x[a] - m).T @ ((x[a] - m) * wa[:, None]) + 1e-9 * np.eye(x.shape[1])
                lq = multivariate_normal(m, c, allow_singular=True).logpdf(x[b])
            else:
                s = x[a][rng.choice(a.sum(), 4000, p=wa)]
                mu, sd = s.mean(0), s.std(0)
                g = GaussianMixture(k, reg_covar=1e-4, random_state=0, max_iter=300).fit((s - mu) / sd)
                lq = g.score_samples((x[b] - mu) / sd) - np.log(sd).sum()
            wb = w[b] / w[b].sum()
            v.append(wb @ (logp[b] - lq - lj[b]))
        loss[name] = float(np.mean(v))
    s = th[rng.choice(len(th), 20000, p=w)]
    z = (s - LOW) / (HIGH - LOW)
    sd = z.std(0) / np.sqrt(1 / 12)
    return dict(planet=int(r["planet"]), visible=bool(r["visible"]), sn=float(r["sn"]), n_eff=float(r["n_eff"]), entropy=float(-(w @ logp)),
                prior_entropy=float(np.log(HIGH - LOW).sum()), sd_rel_prior=sd.tolist(), quantile=r["quantile_of_truth"].tolist(), loss=loss)


if __name__ == "__main__":
    out = {}
    with ProcessPoolExecutor(8) as ex:
        for s in SETS:
            out[s] = list(ex.map(one, sorted((D / s).glob("planet*_seed0.npz"))))
            for sel, name in ((lambda q: True, "all"), (lambda q: q["visible"], "visible"), (lambda q: not q["visible"], "not visible")):
                q = [p for p in out[s] if sel(p)]
                print(f"\n{s} {name}: {len(q)} planets; information gained over the prior {np.mean([p['prior_entropy'] - p['entropy'] for p in q]):.2f} nats (mean)")
                for k in q[0]["loss"]:
                    v = np.array([p["loss"][k] for p in q])
                    print(f"  {k:13s} loss mean {v.mean():6.2f}  median {np.median(v):6.2f}  90 % {np.quantile(v, 0.9):6.2f}")
                print("  posterior sd / prior sd, median:", np.round(np.median([p["sd_rel_prior"] for p in q], 0), 2).tolist())
            qt = np.array([p["quantile"] for p in out[s]])
            print("  truth inside central 68 / 90 %:", np.round([(abs(qt - 0.5) < 0.34).mean(), (abs(qt - 0.5) < 0.45).mean()], 3).tolist())
            sys.stdout.flush()
    (HERE / "out/result.json").write_text(json.dumps(out))
