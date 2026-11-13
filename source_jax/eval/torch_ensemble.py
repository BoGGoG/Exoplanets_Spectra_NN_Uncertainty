"""
Re-predict a PyTorch CNNTimeSeriesRegressor ensemble through the (equivalence-tested) JAX port, with the
label scaler recomputed from the data (the old inference script used a hard-coded scaler, see RESULTS.md).

    python -m source_jax.eval.torch_ensemble --ckpt-dir runs/2025_09_10/out/ensemble/ensemble_2/models/ckpt \
        --out runs/2025_09_10/out/ensemble/ensemble_2/test_predictions/jax_repredict

Writes predictions_{val,test}.npz ([M, N, 6, (mu, sigma^2)] original units + labels), like source_jax.run.
"""

from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np


def stack_checkpoints(ckpt_dir: Path):
    from source_jax.torch_compat import load_torch_cnn

    paths = sorted(Path(ckpt_dir).glob("*.ckpt"), key=lambda p: int(p.stem.rsplit("_", 1)[-1]))
    loaded = [load_torch_cnn(p)[:2] for p in paths]
    models = [m for m, _ in loaded]
    states = [s for _, s in loaded]
    stack = lambda *xs: jnp.stack(xs) if eqx.is_array(xs[0]) else xs[0]  # noqa: E731
    return (
        jax.tree_util.tree_map(stack, *models),
        jax.tree_util.tree_map(stack, *states),
        [p.name for p in paths],
    )


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    jax.config.update("jax_default_matmul_precision", "highest")

    from source_jax.data import load_dataset
    from source_jax.train import predict, predictions_original_units

    models, states, names = stack_checkpoints(Path(args.ckpt_dir))
    print(f"{len(names)} members: {names}")
    data = load_dataset()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split, x, y in (("val", data.x_val, data.y_val), ("test", data.x_test, data.y_test)):
        mu, s2 = predict(models, states, x)
        np.savez_compressed(
            out / f"predictions_{split}.npz",
            predictions=predictions_original_units(mu, s2, data.scaler),
            labels=data.scaler.inverse_mu(y.astype(np.float64)).astype(np.float32),
        )
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
