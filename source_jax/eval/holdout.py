"""
Metrics for the hold-out test (slice 006): how the error bars of an ensemble behave on spectra from a region of label space
that was removed from training (``ood``) compared with normal validation spectra.

All inputs in original units: ``pred`` [M, N, D, 2] (mu, sigma^2 per member), ``y`` [N, D]. Combination (a) of
``source_jax.eval.metrics.combine`` (moment matching): sigma_tot^2 = Var_i mu_i + mean_i sigma_i^2.

Growth ratio (rule O1): r = (RMSE_ood / RMSE_val) / (median sigma_tot,ood / median sigma_tot,val) per target.
r = 1: the error bars grow as much as the errors off the data; r > 1: over-confident off the data. It factors out that
sigma_tot is already too wide on validation spectra (pull width 0.6-0.8). The RMSE is dominated by a few extreme spectra, the median
sigma_tot is not: ``growth_ratio_robust`` uses the median absolute error instead (reported next to r).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from source_jax.eval.metrics import combine, coverage, fit_variance_scale


def ensemble_stats(pred: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Per target [D]: rmse, median sigma_tot / stat / syst, total pull std, 68 / 95 % coverage, rank correlation of sigma_stat with |error|."""
    y = np.asarray(y, dtype=np.float64)
    c = combine(pred)
    err = c["mu"] - y
    cov = coverage(c["mu"], c["s2_tot"], y, gammas=(0.683, 0.954))
    sig_stat = np.sqrt(c["s2_stat"])
    rho = np.array([spearmanr(sig_stat[:, d], np.abs(err[:, d]))[0] for d in range(y.shape[1])])
    return dict(
        rmse=np.sqrt((err**2).mean(0)),
        med_abs_err=np.median(np.abs(err), 0),
        sig_tot=np.median(np.sqrt(c["s2_tot"]), 0),
        sig_stat=np.median(sig_stat, 0),
        sig_syst=np.median(np.sqrt(c["s2_syst"]), 0),
        pull_tot_std=(err / np.sqrt(c["s2_tot"])).std(0),
        # off the data the error can be a shared bias of all members (std hides it): mean and rms of the pull as well
        pull_tot_mean=(err / np.sqrt(c["s2_tot"])).mean(0),
        pull_tot_rms=np.sqrt(((err / np.sqrt(c["s2_tot"])) ** 2).mean(0)),
        bias=err.mean(0),
        cov68=cov[0.683],
        cov95=cov[0.954],
        rho_stat_err=rho,
        w=typical_factor(pred, y),
    )


# ----------------------------------------------------------------------------- slice 008
MAD_GAUSS = 0.6745  # median |z| of a standard normal

# Hard targets of the slice 008 rules (fixed 2026-12-02 from slice 006 beta = 0 on ood_val, w >= 1.3): indices into the 6 targets.
HARD_TARGETS = {"hot": [0, 1, 2, 3, 4, 5], "band": [0]}


def typical_factor(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Per target: w = median over spectra of |pull| / 0.6745, pull = (mu - y) / sigma_tot (moment matching). w = 1: honest error bars;
    w = 2: a typical error bar is half the right size; w < 1: too wide. Per spectrum, so not set by the few spectra with huge sigma.
    """
    c = combine(pred)
    pull = (c["mu"] - np.asarray(y, dtype=np.float64)) / np.sqrt(c["s2_tot"])
    return np.median(np.abs(pull), 0) / MAD_GAUSS


def validation_rules(val_nll_mean: float, val_nll_ref: float, rmse: np.ndarray, rmse_ref: np.ndarray,
                     member_rmse: np.ndarray, member_rmse_ref_median: np.ndarray) -> dict:
    """
    Slice 008 rules V (validation may be slightly hurt), against beta = 0 of the same region:
    V1 mean member val NLL <= ref + 0.3; V2 ensemble-mean val RMSE <= 1.15 x ref on every target;
    V3 every member's val RMSE <= 2 x the median beta = 0 member, per target. ``member_rmse`` [M, D] (or [seeds * M, D]).
    """
    v1 = bool(val_nll_mean <= val_nll_ref + 0.3)
    v2 = bool(np.all(rmse <= 1.15 * rmse_ref))
    v3 = bool(np.all(member_rmse <= 2 * member_rmse_ref_median[None]))
    return dict(V1=v1, V2=v2, V3=v3, V=v1 and v2 and v3, dnll=float(val_nll_mean - val_nll_ref),
                rmse_ratio=(rmse / rmse_ref).tolist(),
                worst_member_ratio=(member_rmse / member_rmse_ref_median[None]).max(0).tolist())


def help_rules(region: str, sig_stat, sig_stat_ref, sig_stat_ref_range, w, w_ref, rmse, rmse_ref, v_ok: bool) -> dict:
    """
    Slice 008 rules P on ood_test, against beta = 0 of the same region (all per target, [D]; values = mean over the seeds present):
    P1 median sigma_stat above the beta = 0 mean by more than the beta = 0 seed range (max - min), on more than half of the hard targets;
    P2 |log w| <= 0.7 |log w_ref| on more than half of the hard targets; P3 ood RMSE <= 1.2 x ref on every hard target; P4 = V.
    """
    hard = HARD_TARGETS[region]
    sig_stat, sig_stat_ref, rng = (np.asarray(a, dtype=float)[hard] for a in (sig_stat, sig_stat_ref, sig_stat_ref_range))
    w, w_ref, rmse, rmse_ref = (np.asarray(a, dtype=float)[hard] for a in (w, w_ref, rmse, rmse_ref))
    half = len(hard) / 2
    p1 = (sig_stat - sig_stat_ref) > rng
    p2 = np.abs(np.log(w)) <= 0.7 * np.abs(np.log(w_ref))
    p3 = rmse <= 1.2 * rmse_ref
    out = dict(P1=bool(p1.sum() > half), P2=bool(p2.sum() > half), P3=bool(p3.all()), P4=bool(v_ok),
               n_p1=int(p1.sum()), n_p2=int(p2.sum()), mean_abs_log_w=float(np.abs(np.log(w)).mean()),
               mean_abs_log_w_ref=float(np.abs(np.log(w_ref)).mean()))
    out["helps"] = out["P1"] and out["P2"] and out["P3"] and out["P4"]
    return out


def growth_ratio(ood: dict, val: dict) -> np.ndarray:
    """r per target (module docstring) from two ``ensemble_stats`` results."""
    return (ood["rmse"] / val["rmse"]) / (ood["sig_tot"] / val["sig_tot"])


def growth_ratio_robust(ood: dict, val: dict) -> np.ndarray:
    """As ``growth_ratio`` with the median absolute error instead of the RMSE (not dominated by a few extreme spectra; reported, not judged)."""
    return (ood["med_abs_err"] / val["med_abs_err"]) / (ood["sig_tot"] / val["sig_tot"])


def val_factor_transfer(pred_val, y_val, pred_ood, y_ood) -> dict[str, np.ndarray]:
    """Per-target variance factor k fitted on validation (variant (d)); total pull std with sigma_tot^2 * k on val (= 1 by construction) and on ood."""
    k = fit_variance_scale(pred_val, np.asarray(y_val, dtype=np.float64))
    out = {"k": k}
    for name, p, y in (("val", pred_val, y_val), ("ood", pred_ood, y_ood)):
        c = combine(p, var_scale=k)
        out[f"pull_std_{name}"] = ((c["mu"] - np.asarray(y, dtype=np.float64)) / np.sqrt(c["s2_tot"])).std(0)
    return out


def binned(pred: np.ndarray, y: np.ndarray, j: int, edges) -> list[dict]:
    """Rows per bin of label ``j`` (edges in original units): n, bin centre and the ``ensemble_stats`` of the spectra in the bin."""
    y = np.asarray(y, dtype=np.float64)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (y[:, j] > lo) & (y[:, j] <= hi)
        if sel.sum() < 20:
            continue
        rows.append(dict(lo=float(lo), hi=float(hi), n=int(sel.sum()), **ensemble_stats(pred[:, sel], y[sel])))
    return rows


def shape(x: np.ndarray) -> np.ndarray:
    """Per-spectrum standardization, as the network input (``(x - mean) / std_unbiased``)."""
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean(1, keepdims=True)) / x.std(1, ddof=1, keepdims=True)


def nn_distance(x_ref: np.ndarray, x_query: np.ndarray) -> np.ndarray:
    """Euclidean distance of each query spectrum to its nearest reference spectrum, both as the network sees them (``shape``)."""
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=1).fit(shape(x_ref))
    return nn.kneighbors(shape(x_query))[0][:, 0]


def region_rows(y: np.ndarray, holdout: dict) -> np.ndarray:
    """Rows of a full-data prediction file (labels ``y``, original units) inside the held-out region: same order as that region's ``ood_test``."""
    from source_jax.data import holdout_mask

    return holdout_mask(np.asarray(y, dtype=np.float64), holdout)


def against_full_data(pred_ood, y_ood, full_stats: dict) -> dict[str, np.ndarray]:
    """
    Same held-out spectra, model trained without them vs. a full-data model (``full_stats`` = ``ensemble_stats`` of the full-data model on these rows):
    growth of the typical error (median |error|) and of the typical error bar (median sigma_tot), and their ratio (1 = the error bars keep pace).
    """
    ho = ensemble_stats(pred_ood, y_ood)
    err, bar = ho["med_abs_err"] / full_stats["med_abs_err"], ho["sig_tot"] / full_stats["sig_tot"]
    return dict(error_growth=err, errorbar_growth=bar, keep_pace=err / bar, cov68=ho["cov68"])
