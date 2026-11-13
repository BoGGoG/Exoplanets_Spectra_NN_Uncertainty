"""Per-member metrics for comparing single models across frameworks (reads predictions_*.npz)."""

from __future__ import annotations

import numpy as np

from source_jax.data import load_dataset


def member_metrics(pred_npz: str, scaler=None) -> dict[str, np.ndarray]:
    """
    Per member: val/test NLL in STANDARDIZED units (= the training loss, sum over targets, mean over
    samples, without constants) and RMSE per target in original units. Input: predictions_{split}.npz.
    """
    f = np.load(pred_npz)
    p, y = f["predictions"].astype(np.float64), f["labels"].astype(np.float64)
    if scaler is None:
        scaler = load_dataset().scaler
    mu_s = (p[..., 0] - scaler.mean) / scaler.scale
    s2_s = p[..., 1] / scaler.var
    y_s = (y - scaler.mean) / scaler.scale
    s2e = s2_s + 1e-8
    nll = (0.5 * np.log(s2e) + 0.5 * (y_s[None] - mu_s) ** 2 / s2e).sum(-1).mean(-1)
    rmse = np.sqrt(((p[..., 0] - y[None]) ** 2).mean(1))
    return dict(nll=nll, rmse=rmse)
