"""
Standard evaluation table for one or more prediction directories (each with predictions_{val,test}.npz).

    python -m source_jax.eval.report DIR [DIR ...] [--names a b ...]

For each set and combination variant: (a) mean, (b) ivw, (a)+(d) variance scale fitted on validation, and,
if ``sigma2_global`` is present, (c) the global sigma_syst head (alone and + (d)). Metrics on the test set.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from source_jax.eval.compare import member_metrics
from source_jax.eval.metrics import fit_variance_scale, summary

METRICS = ("rmse", "cov0.683", "cov0.954", "pull_tot_std", "pull_syst_std", "pull_stat_std",
           "sig_stat/sig_syst", "nll", "cal_err", "ence", "sig_tot_median")


def variant_kwargs(val, test):
    """
    Yield (variant name, kwargs for ``combine`` / ``summary`` on the test set) for all applicable combination
    variants. Variance scales (d) are fitted on the validation set.
    """
    pv, yv = val["predictions"], val["labels"]
    yield "a mean", {}
    yield "b ivw", {"method": "ivw"}
    yield "a+d scaled", {"var_scale": fit_variance_scale(pv, yv)}
    if "sigma2_global" in test.files:
        gv, gt = val["sigma2_global"], test["sigma2_global"]
        yield "c global head", {"s2_syst_global": gt}
        yield "c+d", {"s2_syst_global": gt, "var_scale": fit_variance_scale(pv, yv, s2_syst_global=gv)}


def variants(val, test):
    """Yield (variant name, summary dict) for all applicable combination variants."""
    pt, yt = test["predictions"], test["labels"]
    for name, kw in variant_kwargs(val, test):
        yield name, summary(pt, yt, **kw)


def report(dirs, names=None, metrics=METRICS):
    import polars as pl

    rows = []
    for i, d in enumerate(dirs):
        d = Path(d)
        name = names[i] if names else d.name
        val, test = np.load(d / "predictions_val.npz"), np.load(d / "predictions_test.npz")
        mm = member_metrics(str(d / "predictions_val.npz"))
        for var, s in variants(val, test):
            for m in metrics:
                if m in s:
                    rows.append({"set": name, "M": test["predictions"].shape[0], "variant": var,
                                 "metric": m, **s[m]})
        rows.append({"set": name, "M": test["predictions"].shape[0], "variant": "members",
                     "metric": "val_nll_member_mean", **{t: float(mm["nll"].mean()) for t in s["rmse"]}})
    return pl.DataFrame(rows)


def main(argv=None):
    import polars as pl

    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+")
    p.add_argument("--names", nargs="*")
    p.add_argument("--metrics", nargs="*", default=list(METRICS))
    a = p.parse_args(argv)
    pl.Config.set_tbl_rows(500)
    pl.Config.set_tbl_cols(12)
    pl.Config.set_float_precision(3)
    pl.Config.set_tbl_width_chars(200)
    df = report(a.dirs, a.names, a.metrics)
    print(df.sort(["metric", "variant", "set"]))


if __name__ == "__main__":
    main()
