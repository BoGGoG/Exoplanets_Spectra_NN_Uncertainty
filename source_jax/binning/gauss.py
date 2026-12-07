"""Gaussian helpers for comparing network and exact posteriors (numpy, float64)."""

from __future__ import annotations

import numpy as np

from .toy import PRIOR_MEAN, PRIOR_SD

# chi^2 quantiles with 2 degrees of freedom: P(chi2 <= q) = 1 - exp(-q / 2)
LEVELS = {"68.3": 0.683, "95.4": 0.954}


def to_theta_units(mu_z, L_z):
    """Network output in standardized units -> mean, covariance in theta units. mu_z [..., d], L_z [..., d, d]."""
    mean = PRIOR_MEAN + PRIOR_SD * mu_z
    cov_z = L_z @ np.swapaxes(L_z, -1, -2)
    D = np.diag(PRIOR_SD)
    return mean, D @ cov_z @ D


def mixture_moments(means, covs):
    """Moment-matched Gaussian of an equal-weight mixture. means [M, B, d], covs [M, B, d, d]."""
    m = means.mean(0)
    dev = means - m
    cov = covs.mean(0) + np.einsum("mbi,mbj->bij", dev, dev) / means.shape[0]
    return m, cov


def kl_gauss(mean_p, cov_p, mean_q, cov_q):
    """KL(p || q) for Gaussians, batched [B, d] / [B, d, d]."""
    d = mean_p.shape[-1]
    iq = np.linalg.inv(cov_q)
    diff = mean_q - mean_p
    tr = np.einsum("bij,bji->b", iq, cov_p)
    maha = np.einsum("bi,bij,bj->b", diff, iq, diff)
    _, ld_q = np.linalg.slogdet(cov_q)
    _, ld_p = np.linalg.slogdet(cov_p)
    return 0.5 * (tr + maha - d + ld_q - ld_p)


def sd_corr(cov):
    sd = np.sqrt(np.einsum("bii->bi", cov))
    corr = cov[:, 0, 1] / (sd[:, 0] * sd[:, 1])
    return sd, corr


def chi2(theta, mean, cov):
    diff = theta - mean
    return np.einsum("bi,bij,bj->b", diff, np.linalg.inv(cov), diff)


def coverage(theta, mean, cov) -> dict:
    """Fraction of true theta inside the joint central regions (chi^2, 2 d.o.f.) + binomial standard error."""
    c2 = chi2(theta, mean, cov)
    n = c2.size
    out = {}
    for name, p in LEVELS.items():
        q = -2.0 * np.log(1.0 - p)
        out[name] = dict(frac=float(np.mean(c2 <= q)), nominal=p, se=float(np.sqrt(p * (1 - p) / n)))
    return out


def compare(theta, exact_mean, exact_cov, net_mean, net_cov) -> dict:
    """Per-spectrum metrics (arrays) of network vs exact posterior."""
    kl = kl_gauss(exact_mean, exact_cov, net_mean, net_cov)
    sd_e, rho_e = sd_corr(exact_cov)
    sd_n, rho_n = sd_corr(net_cov)
    zerr = (net_mean - exact_mean) / sd_e
    return dict(kl=kl, sd_ratio=sd_n / sd_e, rho_exact=rho_e, rho_net=rho_n, rho_err=rho_n - rho_e, mean_err_sd=zerr,
                chi2_net=chi2(theta, net_mean, net_cov), chi2_exact=chi2(theta, exact_mean, exact_cov))


def summarize(m: dict, theta, net_mean, net_cov) -> dict:
    """Medians used by the Stage 0a criteria + coverage."""
    return dict(
        n=int(m["kl"].size),
        kl_median=float(np.median(m["kl"])),
        kl_p90=float(np.quantile(m["kl"], 0.9)),
        sd_ratio_median=[float(v) for v in np.median(m["sd_ratio"], 0)],
        sd_ratio_absdev_median=[float(v) for v in np.median(np.abs(m["sd_ratio"] - 1), 0)],
        rho_err_absmedian=float(np.median(np.abs(m["rho_err"]))),
        mean_err_sd_absmedian=[float(v) for v in np.median(np.abs(m["mean_err_sd"]), 0)],
        coverage=coverage(theta, net_mean, net_cov),
    )
