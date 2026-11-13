"""
Framework-agnostic (numpy) evaluation of ensemble predictions.

Input: ``pred`` [M, N, D, 2] with (mu, sigma^2) per member in original units (format of
``ensemble_predictions.npz``) and labels ``y`` [N, D].

Combination (a) "moment matching", the current method:
    mu_bar = mean_i mu_i,  sigma2_stat = Var_i mu_i (ddof=0),  sigma2_syst = mean_i sigma2_i,
    sigma2_tot = sigma2_stat + sigma2_syst.
Naming follows Bahl et al.: "syst" = aleatoric part learned by the heads, "stat" = ensemble spread.

Pulls (each ~N(0, 1) if calibrated; Bahl et al. 2025, Sec. 2.4):
    total       (mu_bar - y) / sigma_tot
    syst        (mu_bar - y) / sigma_syst                       (Eq. 33)
    stat        (mu_i - y) / sigma_stat, per member             (Eq. 36)
    stat_M      (mu_bar - y) / (sigma_stat / sqrt(M))           (Eq. 39, scaled pull)
    member      (mu_i - y) / sigma_i, per member with its own sigma
For the pulls sigma_stat uses the unbiased variance (ddof=1, Eq. 34); ``combine`` keeps ddof=0
for continuity with the RESULTS.md 2026-11-11 numbers (difference: factor M/(M-1)).
"""

from __future__ import annotations

import numpy as np
from scipy.special import erfinv
from scipy.stats import norm

LABEL_NAMES = ["T", "H2O", "CO2", "CH4", "CO", "NH3"]


COMBINE_METHODS = ("mean", "ivw")


def combine(
    pred: np.ndarray, method: str = "mean", var_scale=None, s2_syst_global=None
) -> dict[str, np.ndarray]:
    """
    method "mean": moment matching (a). "ivw": inverse-variance weighting (b), Bahl et al. 2026 Eq. 35:
        mu = sigma2_syst * sum_i mu_i / sigma2_i,   sigma2_syst = 1 / sum_i (1 / sigma2_i).
    In both, sigma2_stat = Var_i mu_i (ddof 0). ``var_scale`` (per target, from ``fit_variance_scale``,
    variant (d)) multiplies sigma2_tot (and both components). ``s2_syst_global`` [N, D] (variant (c), the
    jointly trained global sigma_syst head) replaces sigma2_syst.
    """
    mus, s2 = pred[..., 0].astype(np.float64), pred[..., 1].astype(np.float64)
    s2_stat = mus.var(0)
    if method == "mean":
        mu, s2_syst = mus.mean(0), s2.mean(0)
    elif method == "ivw":
        s2_syst = 1.0 / (1.0 / s2).sum(0)
        mu = s2_syst * (mus / s2).sum(0)
    else:
        raise ValueError(f"method must be one of {COMBINE_METHODS}")
    if s2_syst_global is not None:
        s2_syst = np.asarray(s2_syst_global, dtype=np.float64)
    if var_scale is not None:
        k = np.asarray(var_scale, dtype=np.float64)
        s2_stat, s2_syst = s2_stat * k, s2_syst * k
    return dict(mu=mu, s2_stat=s2_stat, s2_syst=s2_syst, s2_tot=s2_stat + s2_syst)


def fit_variance_scale(
    pred: np.ndarray, y: np.ndarray, method: str = "mean", s2_syst_global=None
) -> np.ndarray:
    """
    Variant (d): per-target factor k for sigma2_tot that maximizes the Gaussian likelihood on (validation)
    data: k = mean((y - mu)^2 / sigma2_tot). Fit on validation, apply to test.
    """
    c = combine(pred, method, s2_syst_global=s2_syst_global)
    return ((y.astype(np.float64) - c["mu"]) ** 2 / c["s2_tot"]).mean(0)


def gaussian_nll_full(mu, s2, y):
    """Full Gaussian NLL per element (with the 0.5 log 2 pi constant)."""
    return 0.5 * np.log(2 * np.pi * s2) + 0.5 * (y - mu) ** 2 / s2


def coverage(mu, s2, y, gammas=(0.683, 0.954, 0.997)) -> dict[float, np.ndarray]:
    """Fraction of points inside the central gamma interval of N(mu, s2), per target."""
    z = np.abs(y - mu) / np.sqrt(s2)
    return {g: (z <= np.sqrt(2) * erfinv(g)).mean(0) for g in gammas}


def calibration_curve(mu, s2, y, n: int = 41):
    """(expected gamma [n], empirical coverage [n, D]) for central intervals."""
    gam = np.linspace(0, 1, n)
    z = np.abs(y - mu) / np.sqrt(s2)
    thr = norm.ppf(0.5 + gam / 2)
    emp = (z[None] <= thr[:, None, None]).mean(1)
    return gam, emp


def calibration_error(mu, s2, y, n: int = 41) -> np.ndarray:
    """Mean |empirical - expected| coverage over the calibration curve, per target."""
    gam, emp = calibration_curve(mu, s2, y, n)
    return np.abs(emp - gam[:, None]).mean(0)


def quantile_edges(v: np.ndarray, n_bins: int) -> np.ndarray:
    """Equal-count bin edges of ``v`` (duplicates removed); the last edge is nudged up so the maximum is included."""
    edges = np.unique(np.quantile(v, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:  # constant v: one bin
        edges = np.repeat(edges, 2)
    edges[-1] = np.nextafter(edges[-1], np.inf)
    return edges


def reliability(mu, s2, y, n_bins: int = 15) -> dict[str, np.ndarray]:
    """
    Regression reliability diagram (Levi et al. 2019) for ONE target (1-D inputs): equal-count bins of the
    predicted sigma; per bin the root mean predicted variance ``rmv`` and the actual ``rmse``. Calibrated
    per spectrum <=> rmse == rmv in every bin. ``ence`` = mean_bins |rmv - rmse| / rmv (0 = perfect).
    """
    mu, s2, y = (np.asarray(a, dtype=np.float64) for a in (mu, s2, y))
    sig = np.sqrt(s2)
    edges = quantile_edges(sig, n_bins)
    idx = np.clip(np.searchsorted(edges, sig, side="right") - 1, 0, len(edges) - 2)
    nb = len(edges) - 1
    n = np.bincount(idx, minlength=nb)
    keep = n > 0
    rmv = np.sqrt(np.bincount(idx, s2, nb)[keep] / n[keep])
    rmse = np.sqrt(np.bincount(idx, (mu - y) ** 2, nb)[keep] / n[keep])
    return dict(rmv=rmv, rmse=rmse, n=n[keep], ence=float(np.mean(np.abs(rmv - rmse) / rmv)))


def pit(mu, s2, y) -> np.ndarray:
    """Probability integral transform Phi((y - mu) / sigma); uniform on [0, 1] if calibrated."""
    return norm.cdf((y - mu) / np.sqrt(s2))


def pull_stats(p: np.ndarray, axis=0) -> dict[str, np.ndarray]:
    return dict(mean=p.mean(axis), std=p.std(axis))


def summary(
    pred: np.ndarray, y: np.ndarray, names=LABEL_NAMES, method: str = "mean", var_scale=None,
    s2_syst_global=None,
) -> dict[str, dict[str, float]]:
    """Per-target scalar metrics of the combined ensemble. Returns {metric: {target: value}}."""
    c = combine(pred, method, var_scale, s2_syst_global)
    mu, y = c["mu"], y.astype(np.float64)
    m = pred.shape[0]
    res = y - mu
    out = {
        "rmse": np.sqrt((res**2).mean(0)),
        "mae": np.abs(res).mean(0),
        "bias": (mu - y).mean(0),
        "nll": gaussian_nll_full(mu, c["s2_tot"], y).mean(0),
        "sig_stat/sig_syst": np.sqrt(c["s2_stat"].mean(0) / c["s2_syst"].mean(0)),
        "member_rmse_mean": np.sqrt(((pred[..., 0] - y[None]) ** 2).mean(1)).mean(0),
        "cal_err": calibration_error(mu, c["s2_tot"], y),
        "ence": np.array([reliability(mu[:, j], c["s2_tot"][:, j], y[:, j])["ence"] for j in range(y.shape[1])]),
        "sig_tot_median": np.median(np.sqrt(c["s2_tot"]), axis=0),
    }
    for g, v in coverage(mu, c["s2_tot"], y).items():
        out[f"cov{g}"] = v
    pt = (mu - y) / np.sqrt(c["s2_tot"])
    ps = (mu - y) / np.sqrt(c["s2_syst"])
    out["pull_tot_mean"], out["pull_tot_std"] = pt.mean(0), pt.std(0)
    out["pull_syst_std"] = ps.std(0)
    if m > 1:
        # (M = 1: no spread, stat pulls undefined)
        sig_stat = np.sqrt(pred[..., 0].astype(np.float64).var(0, ddof=1))
        pstat = (pred[..., 0] - y[None]) / sig_stat[None]
        out["pull_stat_std"] = pstat.std(axis=(0, 1))
        out["pull_statM_std"] = ((mu - y) / (sig_stat / np.sqrt(m))).std(0)
    pmem = (pred[..., 0] - y[None]) / np.sqrt(pred[..., 1])
    out["pull_member_std"] = pmem.std(axis=(0, 1))
    return {k: dict(zip(names, np.asarray(v, dtype=float).tolist())) for k, v in out.items()}


def summary_table(pred: np.ndarray, y: np.ndarray, names=LABEL_NAMES, **kw):
    """Summary as a polars DataFrame (rows = metrics, columns = targets)."""
    import polars as pl

    s = summary(pred, y, names, **kw)
    return pl.DataFrame([{"metric": k, **v} for k, v in s.items()])


def sliced(
    pred: np.ndarray, y: np.ndarray, target: int, bins, slice_on: int | None = None,
    method: str = "mean", var_scale=None, s2_syst_global=None, values=None, combined=None,
):
    """
    Pull/coverage statistics of ``target`` in bins of the true value of ``slice_on``
    (default: the target itself), or of an arbitrary per-spectrum array ``values`` [N] (e.g. the predicted
    mu of the target). ``combined`` (output of ``combine``) skips the recombination. Returns a list of dicts.

    Caveat: slicing on the TRUE value of the same target conditions on the truth, not on the input:
    even a perfectly calibrated posterior is biased toward the prior centre in the edge bins (and with noisy
    labels, the bins also select the noise). Binning on the predicted mu avoids this.
    """
    c = combined if combined is not None else combine(pred, method, var_scale, s2_syst_global)
    slice_on = target if slice_on is None else slice_on
    v = y[:, slice_on] if values is None else np.asarray(values)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (v >= lo) & (v < hi)
        if sel.sum() < 2:
            continue
        mu, yt = c["mu"][sel, target], y[sel, target]
        s2t, s2s, s2y = c["s2_tot"][sel, target], c["s2_stat"][sel, target], c["s2_syst"][sel, target]
        pt = (mu - yt) / np.sqrt(s2t)
        rows.append(dict(
            lo=float(lo), hi=float(hi), n=int(sel.sum()), x_mean=float(v[sel].mean()),
            bias=float((mu - yt).mean()),
            err_q16=float(np.quantile(mu - yt, 0.1587)), err_q84=float(np.quantile(mu - yt, 0.8413)),
            rmse=float(np.sqrt(((mu - yt) ** 2).mean())),
            sig_tot=float(np.sqrt(s2t.mean())), sig_stat=float(np.sqrt(s2s.mean())),
            sig_syst=float(np.sqrt(s2y.mean())),
            pull_mean=float(pt.mean()), pull_std=float(pt.std()),
            cov68=float((np.abs(pt) <= 1).mean()),
            cov95=float((np.abs(pt) <= norm.ppf(0.5 + 0.954 / 2)).mean()),
        ))
    return rows
