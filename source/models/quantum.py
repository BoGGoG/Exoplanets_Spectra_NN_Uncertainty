"""
Hybrid quantum-classical models (QNN_*) and their classical ablations (*_NoQ).

Overview (input: spectrum [B, 51]):
  QNN_01  CNN+dense encoder -> projector -> VQC (make_quantum_layer) -> heads
  QNN_NoQ QNN_01 with the VQC replaced by a Linear layer
  QNN_02  [Linear] -> VQC over full spectrum in chunks (make_quantum_layer_52_to_8) -> MLP -> heads
  QNN_03  [Linear] -> "quantum RNN" circuit (make_time_series_quantum_layer_01) -> MLP -> heads
  QNN_04  small CNN -> (4, 7) -> quantum RNN circuit (make_time_series_quantum_layer_02) -> MLP -> heads
  QNN_05  attention -> QGRU -> (+ attention skip) -> MLP -> heads
  QNN_06  attention -> CNN -> (4, 11) -> quantum RNN circuit (layer_02) -> (+ skip) -> MLP -> heads
  QNN_07  attention -> CNN -> (4, 11) -> QGRU -> (+ skip) -> MLP -> heads
  *_NoQ       quantum part replaced by nn.GRU
  *_NoSigma   only mu is predicted (train with Model_without_Uncertainty_Lit)

IMPORTANT for checkpoint compatibility: attribute names and the order in which
submodules are created must stay as they are.

Ablation caveats (kept as originally implemented):
  - QNN_05_NoQ / QNN_07_NoQ feed the GRU with the raw features, whereas the
    quantum versions feed tanh(features) * pi.
  - QNN_07_NoQ / QNN_07_NoSigma_NoQ do not add q_noise_std noise; QNN_07 does.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from source.models.common import (
    apply_feature_heads,
    cnn_pool_features,
    make_dilated_cnn_encoder,
    make_fc_encoder,
    make_feature_heads,
    make_linear_mixer,
    n_pauli_readout_features,
    reset_weights_default,
)
from source.models.normalizers import MeanStdNormalizer
from source.models.QGRU import QGRU
from source.models.quantum_layers import (
    make_quantum_layer,
    make_quantum_layer_52_to_8,
    make_time_series_quantum_layer_01,
    make_time_series_quantum_layer_02,
)


# ----------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------
class InputAttention(nn.Module):
    """
    Simple single-head self-attention over a sequence.
    Input (B, L, input_dim) -> (attended (B, L, hidden_dim), weights (B, L, L)).
    """

    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.query = nn.Linear(input_dim, hidden_dim)
        self.key = nn.Linear(input_dim, hidden_dim)
        self.value = nn.Linear(input_dim, hidden_dim)
        self.scale = hidden_dim**-0.5

    def forward(self, x):
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # [B, L, L]
        attn_weights = F.softmax(attn_scores, dim=-1)
        attended = torch.matmul(attn_weights, V)  # [B, L, H]
        return attended, attn_weights


class AttnSkip(nn.Module):
    """
    Skip connection from the attention output to the recurrent-core output size:
    (B, L, attention_dim) -> Linear over L -> (B, attention_dim) -> Linear -> (B, out_dim).
    """

    def __init__(self, input_length, attention_dim, qgru_hidden_size):
        super().__init__()
        self.linear1 = nn.Linear(input_length, 1)
        self.linear2 = nn.Linear(attention_dim, qgru_hidden_size)

    def forward(self, x):
        x = x.transpose(1, 2)  # [B, attention_dim, L]
        x = self.linear1(x).squeeze(-1)  # [B, attention_dim]
        return self.linear2(x)


def _init_common(model: nn.Module, hparams: dict):
    """Attributes shared by all QNN models (no parameters, no RNG use)."""
    model.out_features = hparams["n_out_features"]
    model.act = nn.ELU()
    model.normalizer = MeanStdNormalizer()
    model.input_length = hparams["in_length"]
    model.dropout_val = hparams["dropout"]


def _make_attention_cnn(attention_dim: int) -> nn.Sequential:
    """CNN used by QNN_06/07: (B, attention_dim, 51) -> (B, 4, 11)."""
    return nn.Sequential(
        nn.Conv1d(attention_dim, 16, kernel_size=5, stride=1, padding=1),
        nn.BatchNorm1d(16),
        nn.ELU(),
        nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=1),
        nn.BatchNorm1d(32),
        nn.ELU(),
        nn.Conv1d(32, 4, kernel_size=5, stride=2, padding=1),
        nn.BatchNorm1d(4),
    )


def _init_qrnn_circuit_params(qlayer: nn.Module, reupload_scale_init: float):
    """Custom init for the parameters of make_time_series_quantum_layer_01/02."""
    for name, param in qlayer.named_parameters():
        if "reupload_scale" in name:
            torch.nn.init.constant_(param, reupload_scale_init)
        elif "phi" in name or "data_entangles" in name or "memory_entangles" in name:
            torch.nn.init.normal_(param, mean=np.pi / 4.0, std=0.05)
        else:
            torch.nn.init.normal_(param, mean=0.0, std=0.02)


def _to_angles(x: torch.Tensor) -> torch.Tensor:
    """Map features to rotation angles in [-pi, pi]."""
    return torch.tanh(x) * np.pi


def _run_per_sample(qlayer: nn.Module, angles: torch.Tensor) -> torch.Tensor:
    """These TorchLayers are evaluated sample by sample (no batching)."""
    return torch.stack([qlayer(a.flatten()) for a in angles], dim=0)


class _ResetWeightsMixin:
    def reset_weights(self, generator=None):
        reset_weights_default(self, generator)


# ----------------------------------------------------------------------------
# QNN_01 / QNN_NoQ: CNN + dense encoder -> projector -> (VQC | Linear) -> heads
# ----------------------------------------------------------------------------
class QNN_01(_ResetWeightsMixin, nn.Module):
    """CNNTimeSeriesRegressor encoder -> project to n_qubits angles -> VQC -> heads."""

    use_quantum = True

    def __init__(self, hparams: dict, verbose: bool = False):
        super().__init__()
        _init_common(self, hparams)

        self.cnn_encoder, channels = make_dilated_cnn_encoder(
            in_channels=hparams["in_channels"],
            num_blocks=hparams["num_blocks"],
            base_channels=hparams["base_channels"],
            kernel_size=hparams["cnn_enc_kernel_size"],
            stride=hparams["cnn_enc_stride"],
            dropout=self.dropout_val,
        )
        self.fc_encoder = make_fc_encoder(
            self.input_length,
            hparams["fc_enc_hidden_dims"],
            2 * channels,
            self.act,
            self.dropout_val,
        )

        self.n_qubits = hparams["n_qubits"]
        self.latent_dim = 2 * channels
        self.projector = nn.Linear(self.latent_dim, self.n_qubits, bias=True)
        if self.use_quantum:
            self.qlayer = make_quantum_layer(
                n_qubits=self.n_qubits, n_layers=4, q_out=4 * self.n_qubits
            )
        else:
            self.qlayer_substitute = nn.Linear(self.n_qubits, 4 * self.n_qubits)

        self.feature_heads = make_feature_heads(
            4 * self.n_qubits,
            hparams["feature_heads_dims"],
            self.out_features,
            self.act,
            self.dropout_val,
        )
        self.softplus = nn.Softplus(beta=1.0, threshold=20.0)

        # initialize projector small to avoid huge angles at start
        with torch.no_grad():
            self.projector.weight.mul_(0.1)
            self.projector.bias.zero_()

    def forward(self, x):
        """x: (batch, seq_len)"""
        x = self.normalizer(x)
        x = x.unsqueeze(1)
        cnn_enc = cnn_pool_features(self.cnn_encoder(x))
        fc_enc = self.fc_encoder(x.squeeze(1))
        enc = cnn_enc + fc_enc

        angles = _to_angles(self.projector(enc))
        if self.use_quantum:
            q_feats = _run_per_sample(self.qlayer, angles)
        else:
            q_feats = self.qlayer_substitute(angles)
        return apply_feature_heads(self.feature_heads, q_feats, self.softplus)


class QNN_NoQ(QNN_01):
    """QNN_01 with the quantum layer replaced by a Linear layer (ablation)."""

    use_quantum = False


# ----------------------------------------------------------------------------
# QNN_02 / QNN_03: (optional Linear) -> quantum layer on the full spectrum
# ----------------------------------------------------------------------------
class _FullSpectrumQNN(_ResetWeightsMixin, nn.Module):
    """Shared structure of QNN_02 and QNN_03. Subclasses define the quantum layer."""

    def _make_qlayer(self, hparams) -> tuple[nn.Module, int]:
        raise NotImplementedError

    def _post_init(self):
        pass

    def __init__(self, hparams: dict, verbose: bool = False):
        super().__init__()
        _init_common(self, hparams)
        self.enc = nn.Linear(self.input_length, self.input_length)
        self.use_linear_encoder = hparams["use_linear_encoder"]

        self.n_qubits = hparams["n_qubits"]
        self.qlayer, q_out_dim = self._make_qlayer(hparams)
        self.enc_dim = hparams["encoding_dim"]
        self.linear = make_linear_mixer(
            q_out_dim, hparams["linear_dims"], self.enc_dim, self.act, self.dropout_val
        )
        self.feature_heads = make_feature_heads(
            self.enc_dim,
            hparams["feature_heads_dims"],
            self.out_features,
            self.act,
            self.dropout_val,
        )
        self.softplus = nn.Softplus(beta=1.0, threshold=20.0)
        self._post_init()

    def forward(self, x):
        x = self.normalizer(x)
        if self.use_linear_encoder:
            x = self.enc(x)
        # (the original code applied torch.squeeze here, which was a no-op except for
        # batch size 1 where it broke the batch dim; removed)
        q_feats = _run_per_sample(self.qlayer, _to_angles(x))
        enc = self.linear(q_feats)
        return apply_feature_heads(self.feature_heads, enc, self.softplus)


class QNN_02(_FullSpectrumQNN):
    """
    Full spectrum into an 8-qubit circuit: 8 new inputs are uploaded at each of 7 layers.
    """

    def _make_qlayer(self, hparams):
        qlayer = make_quantum_layer_52_to_8(
            n_qubits=self.n_qubits, n_layers=7, q_out=hparams["n_q_out"]
        )
        return qlayer, hparams["n_q_out"]


class QNN_03(_FullSpectrumQNN):
    """
    Full spectrum into a "quantum RNN" circuit (4 data + 4 memory qubits, chunks of 4).
    """

    def _make_qlayer(self, hparams):
        qlayer = make_time_series_quantum_layer_01(
            n_qubits=self.n_qubits, input_length=self.input_length
        )
        return qlayer, 52

    def _post_init(self):
        _init_qrnn_circuit_params(self.qlayer, reupload_scale_init=1.0)


# ----------------------------------------------------------------------------
# QNN_04: small CNN -> (4, 7) -> quantum RNN circuit
# ----------------------------------------------------------------------------
class QNN_04(nn.Module):
    """First a CNN reduces (1, 51) to (4, 7); then the quantum RNN circuit reads 7 steps."""

    def __init__(self, hparams: dict, verbose: bool = False):
        super().__init__()
        _init_common(self, hparams)
        # NOTE: self.enc is created (and saved in checkpoints) but not used in forward.
        self.enc = nn.Linear(self.input_length, self.input_length)
        self.use_linear_encoder = hparams["use_linear_encoder"]

        self.cnn = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, stride=2, padding=1),  # (B, 16, 26)
            nn.BatchNorm1d(16),
            nn.ELU(),
            nn.Conv1d(16, 32, kernel_size=3, stride=2, padding=1),  # (B, 32, 13)
            nn.BatchNorm1d(32),
            nn.ELU(),
            nn.Conv1d(32, 4, kernel_size=3, stride=2, padding=1),  # (B, 4, 7)
            nn.BatchNorm1d(4),
        )

        self.n_qubits = hparams["n_qubits"]
        self.qlayer = make_time_series_quantum_layer_02(
            n_qubits=self.n_qubits, input_length=7
        )
        self.enc_dim = hparams["encoding_dim"]
        self.linear = make_linear_mixer(
            n_pauli_readout_features(self.n_qubits),
            hparams["linear_dims"],
            self.enc_dim,
            self.act,
            self.dropout_val,
        )
        self.feature_heads = make_feature_heads(
            self.enc_dim,
            hparams["feature_heads_dims"],
            self.out_features,
            self.act,
            self.dropout_val,
        )
        self.softplus = nn.Softplus(beta=1.0, threshold=20.0)
        _init_qrnn_circuit_params(self.qlayer, reupload_scale_init=0.5)

    def forward(self, x):
        x = self.normalizer(x)
        angles = _to_angles(self.cnn(x.unsqueeze(1)))  # (B, 4, 7)
        q_feats = _run_per_sample(self.qlayer, angles)
        enc = self.linear(q_feats)
        return apply_feature_heads(self.feature_heads, enc, self.softplus)


# ----------------------------------------------------------------------------
# QNN_05..07 family: attention -> [CNN] -> recurrent core -> + attention skip -> MLP -> heads
# ----------------------------------------------------------------------------
class _AttnRecurrentBase(nn.Module):
    """
    Shared structure of QNN_05, QNN_06, QNN_07 and their NoQ / NoSigma variants.

    Subclasses implement ``_build_core(hparams) -> core_out_dim`` (creating the CNN
    and/or recurrent core as attributes) and ``_core_forward(att) -> (B, core_out_dim)``.
    """

    predict_sigma = True
    qrnn_reupload_init = (
        None  # set to a float to apply _init_qrnn_circuit_params to self.qlayer
    )

    def __init__(self, hparams: dict, verbose: bool = False):
        super().__init__()
        _init_common(self, hparams)
        self.n_qubits = hparams["n_qubits"]
        self.attention_dim = hparams["attention_dim"]
        self.attention = InputAttention(input_dim=1, hidden_dim=self.attention_dim)

        core_out_dim = self._build_core(hparams)

        self.attn_skip = AttnSkip(self.input_length, self.attention_dim, core_out_dim)
        self.skip_scale = nn.Parameter(torch.tensor(0.1), requires_grad=True)

        self.enc_dim = hparams["encoding_dim"]
        self.linear = make_linear_mixer(
            core_out_dim,
            hparams["linear_dims"],
            self.enc_dim,
            self.act,
            self.dropout_val,
        )
        self.feature_heads = make_feature_heads(
            self.enc_dim,
            hparams["feature_heads_dims"],
            self.out_features,
            self.act,
            self.dropout_val,
            n_outputs_per_head=2 if self.predict_sigma else 1,
        )
        if self.predict_sigma:
            self.softplus = nn.Softplus(beta=1.0, threshold=20.0)
        self.sigmoid = nn.Sigmoid()
        self.q_noise_std = hparams.get("q_noise_std", 0.0)

        if self.qrnn_reupload_init is not None:
            _init_qrnn_circuit_params(self.qlayer, self.qrnn_reupload_init)

    def _build_core(self, hparams) -> int:
        raise NotImplementedError

    def _core_forward(self, att: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _add_q_noise(self, h: torch.Tensor) -> torch.Tensor:
        """Regularization noise on the quantum core output during training."""
        if self.training:
            h = h + torch.randn_like(h) * self.q_noise_std
        return h

    def forward(self, x):
        """x: (batch, seq_len)"""
        x = self.normalizer(x)
        att, _ = self.attention(x.unsqueeze(-1))  # (B, L, attention_dim)
        h = self._core_forward(att)  # (B, core_out_dim)
        h = h + self.sigmoid(self.skip_scale) * self.attn_skip(att)
        enc = self.linear(h)
        softplus = self.softplus if self.predict_sigma else None
        return apply_feature_heads(self.feature_heads, enc, softplus)


class QNN_05(_AttnRecurrentBase):
    """attention -> QGRU over the full sequence (51 steps)."""

    def _build_core(self, hparams):
        self.qgru = QGRU(
            input_size=self.attention_dim,
            hidden_size=hparams["qgru_hidden_size"],
            n_qubits=self.n_qubits,
            n_qlayers=2,
            batch_first=True,
            return_sequences=True,
            return_state=False,
            backend="default.qubit",
        )
        return hparams["qgru_hidden_size"]

    def __init__(self, hparams: dict, verbose: bool = False):
        super().__init__(hparams, verbose)
        # initialize IsingZZ phi parameters to small values.
        # NOTE: before the QGRU bugfix this loop matched nothing (VQC weights were
        # not registered), so it only takes effect for models built after the fix.
        for name, param in self.qgru.named_parameters():
            if "ent_weights" in name:
                torch.nn.init.normal_(param, mean=0.0, std=0.1)

    def _core_forward(self, att):
        h = self.qgru(_to_angles(att))[:, -1, :]
        return self._add_q_noise(h)


class QNN_05_NoQ(_AttnRecurrentBase):
    """QNN_05 with nn.GRU instead of QGRU (input not mapped to angles)."""

    def _build_core(self, hparams):
        self.gru = nn.GRU(
            input_size=self.attention_dim,
            hidden_size=hparams["qgru_hidden_size"],
            num_layers=1,
            batch_first=True,
            dropout=0.0,
            bidirectional=False,
        )
        return hparams["qgru_hidden_size"]

    def _core_forward(self, att):
        h = self.gru(att)[0][:, -1, :]
        return self._add_q_noise(h)


class QNN_06(_AttnRecurrentBase):
    """attention -> CNN -> (4, 11) -> own quantum RNN circuit (one big circuit)."""

    qrnn_reupload_init = 0.5

    def _build_core(self, hparams):
        self.cnn = _make_attention_cnn(self.attention_dim)
        self.qlayer = make_time_series_quantum_layer_02(
            n_qubits=self.n_qubits, input_length=11
        )
        return n_pauli_readout_features(self.n_qubits)

    def _core_forward(self, att):
        angles = _to_angles(self.cnn(att.transpose(1, 2)))  # (B, 4, 11)
        # NOTE: q_noise_std is stored but (as originally) not applied in QNN_06.
        return _run_per_sample(self.qlayer, angles)


class QNN_06_NoSigma(QNN_06):
    """QNN_06 predicting only mu."""

    predict_sigma = False


class QNN_07(_AttnRecurrentBase):
    """attention -> CNN -> (4, 11) -> QGRU over 11 steps."""

    def _build_core(self, hparams):
        self.cnn = _make_attention_cnn(self.attention_dim)
        self.qgru = QGRU(
            input_size=4,
            hidden_size=hparams["qgru_hidden_size"],
            n_qubits=self.n_qubits,
            n_qlayers=2,
            batch_first=True,
            return_sequences=True,
            return_state=False,
            backend="default.qubit",
        )
        return hparams["qgru_hidden_size"]

    def _core_forward(self, att):
        angles = _to_angles(self.cnn(att.transpose(1, 2))).transpose(1, 2)  # (B, 11, 4)
        h = self.qgru(angles)[:, -1, :]
        return self._add_q_noise(h)


class QNN_07_NoQ(_AttnRecurrentBase):
    """QNN_07 with nn.GRU instead of QGRU (no angle mapping, no q-noise)."""

    def _build_core(self, hparams):
        self.cnn = _make_attention_cnn(self.attention_dim)
        self.gru = nn.GRU(
            input_size=4,
            hidden_size=hparams["qgru_hidden_size"],
            num_layers=1,
            batch_first=True,
        )
        return hparams["qgru_hidden_size"]

    def _core_forward(self, att):
        cnn_out = self.cnn(att.transpose(1, 2))  # (B, 4, 11)
        return self.gru(cnn_out.transpose(1, 2))[0][:, -1, :]


class QNN_07_NoSigma_NoQ(QNN_07_NoQ):
    """QNN_07_NoQ predicting only mu."""

    predict_sigma = False
