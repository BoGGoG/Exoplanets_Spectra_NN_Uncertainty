"""
Evaluate a Stage 0a ensemble against the exact posterior (slice 007 protocol, test sets A-E) and apply the pass rule.

    JAX_PLATFORMS=cpu $JPY -m source_jax.binning.eval0a --out runs/2026_12_03_stage0a/out

Writes OUT/eval/summary.json (criteria, medians, coverage, per member) and OUT/eval/arrays.npz (per-spectrum metrics for the notebook).
Test sets (theta from the prior, fresh noise and layouts, seeds fixed here):
  A  2000 random layouts from the training distribution          (criteria C1-C4)
  B  the two layouts of plan Fig. 1, 1000 spectra each             (criteria C1-C3, each layout)
  C  finer than training: R log-uniform in [150, 300], 1000        (report only)
  D  one bin over the full range, 1000                             (report only)
  E  merge check on the spectra of A: neighbouring pairs merged, y' = B y, sigma' from B C B^T  (report only)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import layouts as L
from .gauss import compare, mixture_moments, summarize
from .toy import Toy, exact_posterior, simulate_np
from .train0a import load, predict

THRESH = dict(kl=0.05, sd=0.05, rho=0.05, cov_se=2.0)
SEEDS = dict(A=101, B=102, C=103, D=104)
R_RANGE_A = (1.0, 100.0)  # set A = the training distribution of attempt 1 (protocol), the same for every attempt


def run_set(models, toy, lays, rng, n_pad=None):
    LO, HI, M = L.pad(lays, n_pad=n_pad)
    sim = simulate_np(toy, LO, HI, M, rng)
    means, covs = predict(models, LO, HI, sim["y"], sim["sigma"], M)
    em, ec = exact_posterior(sim["fbar"], sim["y"], sim["sigma"], M)
    mm, mc = mixture_moments(means, covs)
    return dict(LO=LO, HI=HI, M=M, sim=sim, means=means, covs=covs, exact_mean=em, exact_cov=ec, mix_mean=mm, mix_cov=mc)


def metrics(r):
    th = r["sim"]["theta"]
    ens = compare(th, r["exact_mean"], r["exact_cov"], r["mix_mean"], r["mix_cov"])
    summ = summarize(ens, th, r["mix_mean"], r["mix_cov"])
    summ["exact_coverage"] = summarize(compare(th, r["exact_mean"], r["exact_cov"], r["exact_mean"], r["exact_cov"]),
                                       th, r["exact_mean"], r["exact_cov"])["coverage"]
    members = []
    for k in range(r["means"].shape[0]):
        mk = compare(th, r["exact_mean"], r["exact_cov"], r["means"][k], r["covs"][k])
        members.append(summarize(mk, th, r["means"][k], r["covs"][k]))
    # spread of the members in units of the exact sd (for Q2-style reading; not a criterion in 0a)
    sd_e = np.sqrt(np.einsum("bii->bi", r["exact_cov"]))
    spread = r["means"].std(0) / sd_e
    summ["member_spread_over_exact_sd_median"] = [float(v) for v in np.median(spread, 0)]
    return ens, summ, members, spread


def criteria(summ, with_coverage: bool):
    c = dict(
        C1_kl=summ["kl_median"] <= THRESH["kl"],
        C2_sd=all(v <= THRESH["sd"] for v in summ["sd_ratio_absdev_median"]),
        C3_rho=summ["rho_err_absmedian"] <= THRESH["rho"],
    )
    if with_coverage:
        c["C4_coverage"] = all(abs(v["frac"] - v["nominal"]) <= THRESH["cov_se"] * v["se"] for v in summ["coverage"].values())
    return c


def merge_check(models, toy, rA):
    """E: merge neighbouring pairs of the same noisy spectrum; compare log det of the covariance before / after."""
    LO, HI, M, sim = rA["LO"], rA["HI"], rA["M"], rA["sim"]
    lays2, ys, ss, keep = [], [], [], []
    for b in range(LO.shape[0]):
        n = int(M[b].sum())
        if n < 2:
            continue
        lo, hi = LO[b, :n], HI[b, :n]
        lo2, hi2, B = L.merge_pairs(lo, hi)
        if lo2.size == n:  # nothing adjacent to merge
            continue
        y2 = B @ sim["y"][b, :n]
        s2 = np.sqrt((B**2) @ sim["sigma"][b, :n] ** 2)
        lays2.append((lo2, hi2)); ys.append(y2); ss.append(s2); keep.append(b)
    keep = np.array(keep)
    LO2, HI2, M2 = L.pad(lays2)
    Y2 = np.zeros_like(LO2); S2 = np.ones_like(LO2); F2 = np.zeros_like(LO2)
    for i, (y2, s2) in enumerate(zip(ys, ss)):
        Y2[i, : y2.size], S2[i, : s2.size] = y2, s2
        F2[i, : y2.size] = toy.fbar(*lays2[i])
    means2, covs2 = predict(models, LO2, HI2, Y2, S2, M2)
    mm2, mc2 = mixture_moments(means2, covs2)
    em2, ec2 = exact_posterior(F2, Y2, S2, M2)
    ld = lambda c: np.linalg.slogdet(c)[1]
    d_net = ld(mc2) - ld(rA["mix_cov"][keep])
    d_exact = ld(ec2) - ld(rA["exact_cov"][keep])
    return dict(n=int(keep.size), dlogdet_net_mean=float(d_net.mean()), dlogdet_net_se=float(d_net.std() / np.sqrt(d_net.size)),
                dlogdet_exact_mean=float(d_exact.mean()), frac_net_narrower=float(np.mean(d_net < 0)),
                frac_exact_narrower=float(np.mean(d_exact < -1e-9)),
                frac_net_narrower_by_more_than_5pct_area=float(np.mean(d_net < 2 * np.log(0.95)))), (keep, d_net, d_exact)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--n-a", type=int, default=2000)
    p.add_argument("--n-other", type=int, default=1000)
    a = p.parse_args(argv)
    out = Path(a.out)
    models, scfg, tcfg = load(out)
    toy = Toy.make()
    ev = out / "eval"
    ev.mkdir(exist_ok=True)
    res, summary, arrays = {}, {}, {}

    rng = np.random.default_rng(SEEDS["A"])
    rA = run_set(models, toy, [L.random_layout(rng, r_range=R_RANGE_A) for _ in range(a.n_a)], rng)  # fixed by the protocol, not by the run
    rng = np.random.default_rng(SEEDS["B"])
    rBf = run_set(models, toy, [L.from_edges(L.FIG1_FINE)] * a.n_other, rng)
    rBc = run_set(models, toy, [L.from_edges(L.FIG1_COARSE)] * a.n_other, rng)
    rng = np.random.default_rng(SEEDS["C"])
    rC = run_set(models, toy, [L.random_layout(rng, r_range=(150.0, 300.0)) for _ in range(a.n_other)], rng)
    rng = np.random.default_rng(SEEDS["D"])
    rD = run_set(models, toy, [L.from_edges([0.5, 9.5])] * a.n_other, rng)

    for name, r, cov_crit in [("A", rA, True), ("B_fine", rBf, False), ("B_coarse", rBc, False), ("C_finer", rC, None), ("D_one_bin", rD, None)]:
        ens, summ, members, spread = metrics(r)
        if cov_crit is not None:
            summ["criteria"] = criteria(summ, cov_crit)
        summ["members"] = members
        summary[name] = summ
        n_bins = r["M"].sum(1)
        lam = 0.5 * (r["LO"] + r["HI"]); width = r["HI"] - r["LO"]
        R_med = np.array([np.median(lam[b, r["M"][b]] / width[b, r["M"][b]]) for b in range(lam.shape[0])])
        for k, v in dict(kl=ens["kl"], sd_ratio=ens["sd_ratio"], rho_err=ens["rho_err"], rho_exact=ens["rho_exact"],
                         mean_err_sd=ens["mean_err_sd"], chi2_net=ens["chi2_net"], chi2_exact=ens["chi2_exact"], spread=spread,
                         n_bins=n_bins, R_median=R_med, exposure=r["sim"]["exposure"], theta=r["sim"]["theta"]).items():
            arrays[f"{name}__{k}"] = v
        res[name] = r

    # example posteriors (exact + members) for the notebook: first 8 spectra of B fine / coarse, A
    for name in ("B_fine", "B_coarse", "A"):
        r = res[name]
        sl = slice(0, 8)
        for k in ("exact_mean", "exact_cov", "mix_mean", "mix_cov"):
            arrays[f"ex_{name}__{k}"] = r[k][sl]
        arrays[f"ex_{name}__means"] = r["means"][:, sl]
        arrays[f"ex_{name}__covs"] = r["covs"][:, sl]
        for k in ("y", "sigma", "theta", "fbar"):
            arrays[f"ex_{name}__{k}"] = r["sim"][k][sl]
        arrays[f"ex_{name}__LO"], arrays[f"ex_{name}__HI"], arrays[f"ex_{name}__M"] = r["LO"][sl], r["HI"][sl], r["M"][sl]

    summary["E_merge"], (keep, d_net, d_exact) = merge_check(models, toy, rA)
    arrays.update({"E__index_in_A": keep, "E__dlogdet_net": d_net, "E__dlogdet_exact": d_exact})

    passed = all(all(summary[n]["criteria"].values()) for n in ("A", "B_fine", "B_coarse"))
    summary["decision"] = dict(passed=bool(passed), thresholds=THRESH,
                               rule="C1-C3 on A, B_fine, B_coarse; C4 on A (docs/slices/007-binning-independent-plan.md)")
    (ev / "summary.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(ev / "arrays.npz", **arrays)
    for n in ("A", "B_fine", "B_coarse", "C_finer", "D_one_bin"):
        s = summary[n]
        print(f"{n:10s} KL med {s['kl_median']:.4f}  |sd-1| med {np.round(s['sd_ratio_absdev_median'], 4)}  "
              f"|drho| med {s['rho_err_absmedian']:.4f}  cov68 {s['coverage']['68.3']['frac']:.3f} cov95 {s['coverage']['95.4']['frac']:.3f}"
              f"  {s.get('criteria', '')}")
    print("E merge:", summary["E_merge"])
    print("PASSED" if passed else "NOT PASSED")


if __name__ == "__main__":
    main()
