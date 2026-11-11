import matplotlib
import pytest
import torch

matplotlib.use("Agg")

# Small hparams that are valid for every model in the registry.
SMALL_HPARAMS = dict(
    in_length=51, n_out_features=6, dropout=0.1, in_channels=1, num_blocks=3,
    base_channels=8, cnn_enc_kernel_size=7, cnn_enc_stride=2,
    fc_enc_hidden_dims=[20, 16], feature_heads_dims=[12, 10], n_qubits=4,
    use_linear_encoder=True, n_q_out=12, encoding_dim=16, linear_dims=[14],
    attention_dim=4, qgru_hidden_size=8, q_noise_std=0.01, gru_hidden_size=8,
    gru_num_layers=2, gru_dropout=0.1, activation="elu",
    y_predictor_hidden_dims=[10], sigma_predictor_hidden_dims=[9], input_noise=0.0,
)
# per-model overrides (circuits with fixed qubit counts)
OVERRIDES = {
    "QNN_02": {"n_qubits": 8},
    "QNN_03": {"n_qubits": 8},
    "QNN_04": {"n_qubits": 6},
    "QNN_06": {"n_qubits": 6},
    "QNN_06_NoSigma": {"n_qubits": 6},
    "CNNTimeSeriesRegressorT": {"n_out_features": 1},
}


@pytest.fixture
def spectra():
    g = torch.Generator().manual_seed(0)
    return torch.randn(3, 51, generator=g) * 0.3 + 1.0
