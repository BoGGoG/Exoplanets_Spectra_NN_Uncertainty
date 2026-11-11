"""
Shared building blocks for all models.

IMPORTANT: The helper functions below create submodules with exactly the same
names as the original (hand-written) code. Checkpoints store parameters under
these names (e.g. ``feature_heads.0.feature_head_0_fc_1.weight``), so do not
rename anything here without a migration for old checkpoints.

Construction order also matters: modules are created in the same order as in
the original code so that seeded runs consume the RNG identically.
"""

from collections import namedtuple
from typing import Optional, Sequence

import torch
import torch.nn as nn

# Model output as named tuple instead of dict, because of logging issues with dicts:
# if self.example_input_array is set and the graph is logged, the output must be a tuple.
ModelOutput = namedtuple("ModelOutput", ["mus", "sigmas2"])

torch.set_float32_matmul_precision("highest")

# Note: these are shared module instances. That is fine because activations are stateless.
activations = {
    "relu": nn.ReLU(),
    "elu": nn.ELU(),
    "leaky_relu": nn.LeakyReLU(),
    "tanh": nn.Tanh(),
    "gelu": nn.GELU(),
    "silu": nn.SiLU(),
}


class NLLLossMultivariate:
    """
    Gaussian negative log likelihood (up to constants) for multivariate regression
    with a diagonal covariance:

        0.5 * log(sigma^2) + alpha * 0.5 * (y_true - mu)^2 / sigma^2

    alpha = 1 gives the proper NLL; alpha != 1 re-weights the residual term.

    Shapes: y_pred, sigmas2_pred, y_true: [batch, n_out_features].
    reduction: "mean" (sum over features, mean over batch), "sum" (sum over both),
    anything else (e.g. None) returns the per-element losses.
    """

    def __init__(self, reduction: Optional[str] = "mean", alpha: float = 1.0):
        self.reduction = reduction
        self.alpha = alpha

    def forward(self, y_pred, sigmas2_pred, y_true):
        assert y_pred.shape == sigmas2_pred.shape == y_true.shape
        eps = 1e-8  # avoid log(0) and division by zero

        losses = 0.5 * torch.log(sigmas2_pred + eps) + self.alpha * 0.5 * (
            (y_true - y_pred) ** 2
        ) / (sigmas2_pred + eps)
        if self.reduction == "mean":
            return losses.sum(dim=1).mean()
        if self.reduction == "sum":
            return losses.sum(dim=1).sum()
        return losses

    def __call__(self, y_pred, sigmas2_pred, y_true):
        return self.forward(y_pred, sigmas2_pred, y_true)


def add_mlp_layers(
    seq: nn.Sequential,
    in_dim: int,
    hidden_dims: Sequence[int],
    act: nn.Module,
    dropout: float,
    prefix: str,
) -> int:
    """
    Append ``Linear -> act -> Dropout`` blocks to ``seq`` with names
    ``{prefix}{i}``, ``{prefix}{i}_act``, ``{prefix}{i}_dropout``.
    Returns the output dimension.
    """
    current_dim = in_dim
    for i, hidden_dim in enumerate(hidden_dims):
        seq.add_module(f"{prefix}{i}", nn.Linear(current_dim, hidden_dim))
        seq.add_module(f"{prefix}{i}_act", act)
        seq.add_module(f"{prefix}{i}_dropout", nn.Dropout(dropout))
        current_dim = hidden_dim
    return current_dim


def make_feature_heads(
    in_dim: int,
    hidden_dims: Sequence[int],
    n_out_features: int,
    act: nn.Module,
    dropout: float,
    n_outputs_per_head: int = 2,
) -> nn.ModuleList:
    """
    One small MLP per target variable. Each head outputs ``n_outputs_per_head``
    numbers: 2 = (mu, raw sigma^2), 1 = mu only.
    """
    heads = nn.ModuleList()
    for i in range(n_out_features):
        head = nn.Sequential()
        last_dim = add_mlp_layers(
            head, in_dim, hidden_dims, act, dropout, prefix=f"feature_head_{i}_fc_"
        )
        head.add_module(
            f"feature_head_{i}_fc_last", nn.Linear(last_dim, n_outputs_per_head)
        )
        heads.append(head)
    return heads


def apply_feature_heads(
    heads: nn.ModuleList, enc: torch.Tensor, softplus: Optional[nn.Module] = None
):
    """
    Run all heads on the shared encoding.
    With ``softplus`` given: returns ModelOutput(mus, sigmas2=softplus(raw)).
    Without: returns only mus with shape [batch, n_out_features].
    """
    outputs = [head(enc) for head in heads]
    mus = torch.stack([o[:, 0] for o in outputs], dim=1)
    if softplus is None:
        return mus
    sigmas2 = torch.stack([softplus(o[:, 1]) for o in outputs], dim=1)
    return ModelOutput(mus=mus, sigmas2=sigmas2)


def make_linear_mixer(
    in_dim: int,
    linear_dims: Sequence[int],
    enc_dim: int,
    act: nn.Module,
    dropout: float,
) -> nn.Sequential:
    """MLP ``linear_fc_*`` used by the QNN models after the (quantum) feature extractor."""
    seq = nn.Sequential()
    last_dim = add_mlp_layers(
        seq, in_dim, linear_dims, act, dropout, prefix="linear_fc_"
    )
    seq.add_module("linear_fc_last", nn.Linear(last_dim, enc_dim))
    seq.add_module("linear_fc_last_act", act)
    seq.add_module("linear_fc_last_dropout", nn.Dropout(dropout))
    return seq


def make_dilated_cnn_encoder(
    in_channels: int,
    num_blocks: int,
    base_channels: int,
    kernel_size: int,
    stride: int,
    dropout: float,
) -> tuple[nn.Sequential, int]:
    """
    Stack of Conv1d blocks with doubling channels and dilation (1, 2, 4, ...).
    Returns (encoder, out_channels).

    Note: padding is ``3 * dilation`` independent of ``kernel_size``. That is
    "same"-like padding only for kernel_size=7. Kept as-is so that trained
    checkpoints stay valid (see docs/slices for discussion).
    """
    layers = []
    channels = in_channels
    for i in range(num_blocks):
        out_channels = base_channels * (2**i)
        dilation = 2**i
        layers.append(
            nn.Sequential(
                nn.Conv1d(
                    in_channels=channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=dilation * 3,
                    dilation=dilation,
                ),
                nn.BatchNorm1d(out_channels),
                nn.SiLU(inplace=True),
                nn.Dropout(dropout),
            )
        )
        channels = out_channels
    return nn.Sequential(*layers), channels


def make_fc_encoder(
    in_dim: int,
    hidden_dims: Sequence[int],
    out_dim: int,
    act: nn.Module,
    dropout: float,
) -> nn.Sequential:
    """Dense encoder ``fc_*`` + ``fc_last`` used in parallel to the CNN encoder."""
    seq = nn.Sequential()
    last_dim = add_mlp_layers(seq, in_dim, hidden_dims, act, dropout, prefix="fc_")
    seq.add_module("fc_last", nn.Linear(last_dim, out_dim))
    return seq


def cnn_pool_features(z: torch.Tensor) -> torch.Tensor:
    """Global average and max pooling over the length dim: (B, C, L) -> (B, 2C)."""
    avg_pool = torch.mean(z, dim=-1)
    max_pool, _ = torch.max(z, dim=-1)
    return torch.cat([avg_pool, max_pool], dim=1)


def reset_weights_default(
    module: nn.Module, generator: Optional[torch.Generator] = None
):
    """
    Re-initialize a model from scratch (used to create independent ensemble members):
      - Linear: Xavier uniform weights, zero bias
      - Conv1d: Kaiming uniform weights, zero bias
      - BatchNorm: affine params reset to (1, 0) and running stats cleared

    Parameters of other modules (e.g. GRUs, attention, quantum layers) are NOT
    touched; they keep whatever values the model had before.
    """
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight, generator=generator, gain=1.0)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        if isinstance(m, nn.Conv1d):
            nn.init.kaiming_uniform_(
                m.weight, generator=generator, a=0, nonlinearity="relu"
            )
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.reset_parameters()  # also resets running stats


def n_pauli_readout_features(n_qubits: int) -> int:
    """Number of outputs when measuring X, Y, Z per qubit plus all unique ZZ pairs."""
    return 3 * n_qubits + (n_qubits * (n_qubits - 1)) // 2
