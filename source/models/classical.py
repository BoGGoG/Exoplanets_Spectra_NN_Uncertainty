"""
Classical (non-quantum) regression models: spectrum [batch, in_length] -> per-target
mean and variance (ModelOutput).

Model_01 / Model_02 are early prototypes, Model_03 was used in early hpopt runs,
CNNTimeSeriesRegressor is the main model used in the paper, and
CNNTimeSeriesRegressorT is its temperature-only variant (no per-spectrum normalization).
"""

import torch
import torch.nn as nn

from source.models.common import (
    ModelOutput,
    activations,
    add_mlp_layers,
    apply_feature_heads,
    cnn_pool_features,
    make_dilated_cnn_encoder,
    make_fc_encoder,
    make_feature_heads,
    reset_weights_default,
)
from source.models.normalizers import MeanStdNormalizer


class Model_01(nn.Module):
    """
    Prototype: Spectrum -> MLP -> one MLP head per target (mu, sigma^2).
    """

    def __init__(self, hparams, verbose=False):
        super().__init__()
        self.verbose = verbose
        self.in_length = hparams["in_length"]
        self.normalizer = MeanStdNormalizer()
        self.out_features = hparams["n_out_features"]

        self.fc = nn.Sequential()
        self.act = nn.ELU()
        last_fc_layer_dim = add_mlp_layers(
            self.fc, self.in_length, [300, 300], self.act, 0.1, prefix="fc_"
        )
        self.feature_heads = make_feature_heads(
            last_fc_layer_dim, [200, 200], self.out_features, self.act, 0.1
        )
        self.softplus = nn.Softplus(beta=1.0, threshold=20.0)

    def forward(self, x):
        x = self.normalizer(x)
        x = self.fc(x)
        return apply_feature_heads(self.feature_heads, x, self.softplus)


class Model_02(nn.Module):
    """
    Prototype: Spectrum -> (bidirectional GRU + MLP, summed) -> one MLP head per target.
    """

    def __init__(self, hparams, verbose=False):
        super().__init__()
        self.verbose = verbose
        self.in_length = hparams["in_length"]
        self.normalizer = MeanStdNormalizer()
        self.out_features = hparams["n_out_features"]
        self.gru = nn.GRU(
            input_size=1,
            hidden_size=hparams["gru_hidden_size"],
            num_layers=hparams["gru_num_layers"],
            batch_first=True,
            dropout=hparams["gru_dropout"] if hparams["gru_num_layers"] > 1 else 0.0,
            bidirectional=True,
        )
        gru_output_dim = hparams["gru_hidden_size"] * 2  # bidirectional
        self.act = nn.ELU()

        self.fc = nn.Sequential()
        last_dim = add_mlp_layers(
            self.fc, self.in_length, [300, 300], self.act, 0.1, prefix="fc_"
        )
        self.fc.add_module("fc_last", nn.Linear(last_dim, gru_output_dim))

        self.feature_heads = make_feature_heads(
            gru_output_dim, [200, 200], self.out_features, self.act, 0.1
        )
        self.softplus = nn.Softplus(beta=1.0, threshold=20.0)

    def forward(self, x):
        x = self.normalizer(x)
        x_enc_fc = self.fc(x)
        x_enc_gru = self.gru(x.unsqueeze(-1))[0][:, -1, :]  # last output
        x = x_enc_fc + x_enc_gru
        return apply_feature_heads(self.feature_heads, x, self.softplus)


class CNNTimeSeriesRegressor(nn.Module):
    """
    Main model of the paper.

    Spectrum -> per-spectrum mean/std normalization
             -> [dilated CNN encoder -> global avg+max pooling]  +  [dense encoder]
             -> one MLP head per target, each predicting (mu, sigma^2).

    hparams: in_channels, num_blocks, base_channels, cnn_enc_kernel_size,
    cnn_enc_stride, fc_enc_hidden_dims, feature_heads_dims, n_out_features,
    in_length, dropout, [input_noise].
    """

    use_input_normalizer = True

    def __init__(self, hparams: dict, verbose: bool = False):
        super().__init__()
        self.out_features = hparams["n_out_features"]
        self.act = nn.ELU()
        if self.use_input_normalizer:
            self.normalizer = MeanStdNormalizer()
        self.input_length = hparams["in_length"]
        self.dropout_val = hparams["dropout"]
        self.input_noise = hparams.get("input_noise", 0.0)
        if verbose or self.input_noise > 0.0:
            print(f"Using input noise of {self.input_noise}")

        self.cnn_encoder, channels = make_dilated_cnn_encoder(
            in_channels=hparams["in_channels"],
            num_blocks=hparams["num_blocks"],
            base_channels=hparams["base_channels"],
            kernel_size=hparams["cnn_enc_kernel_size"],
            stride=hparams["cnn_enc_stride"],
            dropout=self.dropout_val,
        )
        # dense encoder outputs the same dimension as the pooled CNN encoding
        self.fc_encoder = make_fc_encoder(
            self.input_length,
            hparams["fc_enc_hidden_dims"],
            2 * channels,
            self.act,
            self.dropout_val,
        )
        self.feature_heads = make_feature_heads(
            2 * channels,
            hparams["feature_heads_dims"],
            self.out_features,
            self.act,
            self.dropout_val,
        )
        self.softplus = nn.Softplus(beta=1.0, threshold=20.0)

    def forward(self, x):
        """x: (batch, seq_len)"""
        if self.use_input_normalizer:
            x = self.normalizer(x)
        if self.input_noise > 0.0 and self.training:
            x = x + self.input_noise * torch.randn_like(x)
        x = x.unsqueeze(1)  # add channel dim
        cnn_enc = cnn_pool_features(self.cnn_encoder(x))
        fc_enc = self.fc_encoder(x.squeeze(1))
        enc = cnn_enc + fc_enc
        return apply_feature_heads(self.feature_heads, enc, self.softplus)

    def reset_weights(self, generator=None):
        reset_weights_default(self, generator)


class CNNTimeSeriesRegressorT(CNNTimeSeriesRegressor):
    """
    Same as CNNTimeSeriesRegressor but used for temperature-only prediction and
    WITHOUT per-spectrum normalization (ModelT_Lit normalizes per wavelength bin
    with training-set statistics instead).
    """

    use_input_normalizer = False


class Model_03(nn.Module):
    """
    MLP encoder -> y_predictor (mu); then sigma_predictor gets [encoding, mu] and
    predicts sigma^2. (Architecture suggested by Konstantin and Alex.)
    """

    def __init__(self, hparams, verbose=False):
        super().__init__()
        self.verbose = verbose
        self.in_length = hparams["in_length"]
        self.normalizer = MeanStdNormalizer()
        self.out_features = hparams["n_out_features"]
        self.dropout_val = dp_val = hparams["dropout"]
        self.act = activations[hparams["activation"]]

        self.fc = nn.Sequential()
        last_fc_layer_dim = add_mlp_layers(
            self.fc,
            self.in_length,
            hparams["fc_enc_hidden_dims"],
            self.act,
            dp_val,
            "fc_",
        )

        self.y_predictor = nn.Sequential()
        last_dim = add_mlp_layers(
            self.y_predictor,
            last_fc_layer_dim,
            hparams["y_predictor_hidden_dims"],
            self.act,
            dp_val,
            prefix="y_predictor_fc_",
        )
        self.y_predictor.add_module(
            "y_predictor_fc_last", nn.Linear(last_dim, self.out_features)
        )

        self.sigma_predictor = nn.Sequential()
        last_dim = add_mlp_layers(
            self.sigma_predictor,
            last_fc_layer_dim + self.out_features,
            hparams["sigma_predictor_hidden_dims"],
            self.act,
            dp_val,
            prefix="sigma_predictor_fc_",
        )
        self.sigma_predictor.add_module(
            "sigma_predictor_fc_last", nn.Linear(last_dim, self.out_features)
        )
        self.sigma_predictor.add_module(
            "sigma_predictor_softplus", nn.Softplus(beta=1.0, threshold=20.0)
        )

    def reset_weights(self, generator=None):
        reset_weights_default(self, generator)

    def forward(self, x):
        x = self.normalizer(x)
        encoding = self.fc(x)
        mus = self.y_predictor(encoding)
        sigmas2 = self.sigma_predictor(torch.cat([encoding, mus], dim=1))
        return ModelOutput(mus=mus, sigmas2=sigmas2)
