"""
Load PyTorch ``CNNTimeSeriesRegressor`` checkpoints into the Equinox ``CNNRegressor``.

Conv1d weights are [out, in, k] and Linear weights [out, in] in both frameworks, so weights are copied
as-is. BatchNorm running statistics go into the ``eqx.nn.State``.
"""

from __future__ import annotations

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from source_jax.models.cnn import CNNConfig, CNNRegressor


def read_torch_checkpoint(path: str | Path) -> tuple[dict[str, np.ndarray], dict]:
    """(state_dict without the ``model.`` prefix as numpy, hyper_parameters)."""
    import torch

    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = {
        k.removeprefix("model."): v.detach().cpu().numpy().copy()  # no memory shared with torch
        for k, v in ck["state_dict"].items()
    }
    return sd, dict(ck.get("hyper_parameters", {}))


def _set(model, where, new):
    old = where(model)
    for o, n in zip(old, new):
        if o.shape != n.shape:
            raise ValueError(f"shape mismatch: model {o.shape} vs checkpoint {n.shape}")
    return eqx.tree_at(where, model, new)


def load_state_dict(
    model: CNNRegressor, state: eqx.nn.State, sd: dict[str, np.ndarray], dtype=jnp.float32
):
    """Return (model, state) with the weights of a PyTorch CNNTimeSeriesRegressor state_dict."""

    def a(name):
        # jnp.array copies: on the CPU backend jnp.asarray may alias the numpy buffer, which can alias a
        # torch tensor that torch later updates in place (e.g. BatchNorm running stats).
        return jnp.array(sd[name], dtype=dtype, copy=True)

    used = set()

    def take(name):
        used.add(name)
        return a(name)

    for i in range(len(model.convs)):
        p = f"cnn_encoder.{i}"
        model = _set(
            model,
            lambda m: (m.convs[i].weight, m.convs[i].bias, m.bns[i].weight, m.bns[i].bias),
            (take(f"{p}.0.weight"), take(f"{p}.0.bias")[:, None],  # eqx conv bias: [C, 1]
              take(f"{p}.1.weight"), take(f"{p}.1.bias")),
        )
        state = state.set(
            model.bns[i].state_index, (take(f"{p}.1.running_mean"), take(f"{p}.1.running_var"))
        )
        used.add(f"{p}.1.num_batches_tracked")

    n_fc = len(model.fc_encoder)
    for j in range(n_fc):
        name = "fc_last" if j == n_fc - 1 else f"fc_{j}"
        model = _set(
            model,
            lambda m: (m.fc_encoder[j].weight, m.fc_encoder[j].bias),
            (take(f"fc_encoder.{name}.weight"), take(f"fc_encoder.{name}.bias")),
        )

    for h, head in enumerate(model.heads):
        for j in range(len(head)):
            name = f"feature_head_{h}_fc_last" if j == len(head) - 1 else f"feature_head_{h}_fc_{j}"
            model = _set(
            model,
                lambda m: (m.heads[h][j].weight, m.heads[h][j].bias),
                (take(f"feature_heads.{h}.{name}.weight"), take(f"feature_heads.{h}.{name}.bias")),
            )

    unused = set(sd) - used
    if unused:
        raise ValueError(f"unused keys in state_dict: {sorted(unused)}")
    return model, state


def load_torch_cnn(path: str | Path, dtype=jnp.float32) -> tuple[CNNRegressor, eqx.nn.State, CNNConfig, dict]:
    """Build a CNNRegressor from the checkpoint's hparams and load its weights."""
    sd, hp = read_torch_checkpoint(path)
    cfg = CNNConfig.from_dict(hp)
    model, state = eqx.nn.make_with_state(CNNRegressor)(cfg, key=jax.random.PRNGKey(0))
    model, state = load_state_dict(model, state, sd, dtype)
    return model, state, cfg, hp
