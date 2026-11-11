import warnings

import torch
import torch.nn as nn
import pennylane as qml


def _allow_legacy_missing_vqc(module, incompatible_keys):
    """
    Checkpoints written before the ModuleDict bugfix contain no VQC weights.
    Allow loading them (the VQC weights then keep their random init, which is
    exactly what happened before the fix as well) but warn loudly.
    """
    missing = [
        k
        for k in incompatible_keys.missing_keys
        if any(f"vqc_{g}." in k for g in ("reset", "update", "new"))
    ]
    if missing:
        for k in missing:
            incompatible_keys.missing_keys.remove(k)
        warnings.warn(
            f"QGRU: checkpoint has no quantum (VQC) weights ({len(missing)} tensors missing). "
            "It was trained with the old QGRU bug where VQC weights were never trained or "
            "saved; they are randomly initialized now. Predictions will NOT match training.",
            stacklevel=2,
        )


class QGRU(nn.Module):
    """
    From paper: https://www.mdpi.com/1999-4893/17/4/163
    https://github.com/YuanChenmt/QRNN-Examples/blob/main/Example_of_QGRU_Class.ipynb
    Inputs should be normalized to [-pi, pi]
    """

    def custom_encoding(self, inputs, wires):
        # Apply Hadamard to each qubit to create an unbiased initial state
        for wire in range(self.n_qubits):
            qml.Hadamard(wires=wire)

        scaled_sin = (torch.sin(inputs) + 1) * torch.pi / 2.0  # Y in [0, pi]
        scaled_cos = torch.cos(inputs**2) * torch.pi  # Z in [-pi, pi]
        qml.templates.AngleEmbedding(scaled_sin, rotation="Y", wires=wires)
        qml.templates.AngleEmbedding(scaled_cos, rotation="Z", wires=wires)
        # qml.templates.AngleEmbedding(torch.tanh(inputs), rotation="X", wires=wires)

    def custom_entangler_layer(self, weights, ent_weights, wires, inputs):
        """
        Variational layers with data re-uploading and ring entanglement.

        weights: shape (n_qlayers, n_qubits, 3)
        wires: iterable of wire indices
        ent_weights: shape (n_qlayers, n_qubits) for entangling gates
        inputs: the classical input (length == n_qubits) to re-upload at each layer
        """
        # For each variational layer:
        for l in range(self.n_qlayers):
            if l > 0:  # first layer already encoded
                # --- Data re-uploading ---
                scaled_sin = (torch.sin(inputs) + 1) * torch.pi / 2.0  # Y in [0, pi]
                scaled_cos = torch.cos(inputs**2) * torch.pi  # Z in [-pi, pi]
                qml.templates.AngleEmbedding(scaled_sin, rotation="Y", wires=wires)
                qml.templates.AngleEmbedding(scaled_cos, rotation="Z", wires=wires)

            # --- Ring entanglemen
            for i in range(self.n_qubits):
                # qml.CNOT(wires=[wires[i], wires[(i + 1) % self.n_qubits]])
                qml.IsingZZ(
                    wires=[wires[i], wires[(i + 1) % self.n_qubits]],
                    phi=ent_weights[l, i],
                )

            # --- Parameterized single-qubit rotations ---
            for i, wire in enumerate(wires):
                qml.Rot(*weights[l, i, :], wires=wire)

    def __init__(
        self,
        input_size,
        hidden_size,
        n_qubits=4,
        n_qlayers=4,
        batch_first=True,
        return_sequences=False,
        return_state=False,
        backend="default.qubit",
    ):
        super(QGRU, self).__init__()
        self.n_inputs = input_size
        self.hidden_size = hidden_size
        self.concat_size = self.n_inputs + self.hidden_size
        self.n_qubits = n_qubits
        self.n_qlayers = n_qlayers
        self.backend = backend  # "default.qubit", "qiskit.basicaer", "qiskit.ibm"

        self.batch_first = batch_first
        self.return_sequences = return_sequences
        self.return_state = return_state

        def _circuit(inputs, weights, ent_weights):
            self.custom_encoding(inputs, wires=range(self.n_qubits))
            self.custom_entangler_layer(
                weights, ent_weights, wires=range(self.n_qubits), inputs=inputs
            )
            outputs = []
            for i_q in range(self.n_qubits):
                outputs.append(qml.expval(qml.PauliX(wires=i_q)))
                outputs.append(qml.expval(qml.PauliY(wires=i_q)))
                outputs.append(qml.expval(qml.PauliZ(wires=i_q)))
            # Add all <ZZ> correlators
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    outputs.append(
                        qml.expval(qml.PauliZ(wires=i) @ qml.PauliZ(wires=j))
                    )
            return outputs

        # one circuit (same structure, separate weights) per GRU gate
        self.dev_reset = qml.device("default.qubit", wires=range(self.n_qubits))
        self.dev_update = qml.device("default.qubit", wires=range(self.n_qubits))
        self.dev_new = qml.device("default.qubit", wires=range(self.n_qubits))
        self.qlayer_reset = qml.QNode(_circuit, self.dev_reset, interface="torch")
        self.qlayer_update = qml.QNode(_circuit, self.dev_update, interface="torch")
        self.qlayer_new = qml.QNode(_circuit, self.dev_new, interface="torch")

        weight_shapes = {
            "weights": (self.n_qlayers, self.n_qubits, 3),
            "ent_weights": (self.n_qlayers, self.n_qubits),
        }

        self.clayer_in = torch.nn.Linear(
            self.hidden_size + self.n_inputs, self.n_qubits
        )

        # BUGFIX (2026-11): self.VQC used to be the only reference to these layers and it
        # is a plain dict, so the quantum weights were not registered as parameters ->
        # never trained, never saved in checkpoints, not moved to GPU, re-randomized on
        # every load. Registering them as attributes fixes that. (nn.ModuleDict is not
        # possible because the key "update" clashes with ModuleDict.update.)
        self.vqc_reset = qml.qnn.TorchLayer(self.qlayer_reset, weight_shapes)
        self.vqc_update = qml.qnn.TorchLayer(self.qlayer_update, weight_shapes)
        self.vqc_new = qml.qnn.TorchLayer(self.qlayer_new, weight_shapes)
        self.VQC = {
            "reset": self.vqc_reset,
            "update": self.vqc_update,
            "new": self.vqc_new,
        }
        self.register_load_state_dict_post_hook(_allow_legacy_missing_vqc)
        n_qoutputs = 3 * self.n_qubits + self.n_qubits * (self.n_qubits - 1) // 2
        self.clayer_reset = torch.nn.Linear(n_qoutputs, self.hidden_size)
        self.clayer_update = torch.nn.Linear(n_qoutputs, self.hidden_size)
        self.clayer_new = torch.nn.Linear(n_qoutputs, self.hidden_size)

    def forward(self, x, init_states=None):
        """
        x.shape is (batch_size, seq_length, feature_size)
        recurrent_activation -> sigmoid
        activation -> tanh
        """
        if self.batch_first is True:
            batch_size, seq_length, features_size = x.size()
        else:
            seq_length, batch_size, features_size = x.size()

        if init_states is None:
            h_t = torch.zeros(batch_size, self.hidden_size).to(x.device)  # hidden state
        else:
            h_t = init_states

        output_seq = []

        for t in range(seq_length):
            x_t = x[:, t, :]

            # Concatenate input and hidden state
            v_t = torch.cat((h_t, x_t), dim=1)

            v_t = self.clayer_in(v_t)

            reset_out = self.VQC["reset"](v_t)
            r_t = torch.sigmoid(self.clayer_reset(reset_out))  # reset gate

            z_t = torch.sigmoid(
                self.clayer_update(self.VQC["update"](v_t))
            )  # update gate

            combined_r = r_t * h_t
            v_t_new = torch.cat((combined_r, x_t), dim=1)
            y_t_new = self.clayer_in(v_t_new)

            h_tilde = torch.tanh(self.clayer_new(self.VQC["new"](y_t_new)))  # new gate

            # Compute the new hidden state
            h_t = z_t * h_t + (1 - z_t) * h_tilde

            if self.return_sequences:
                output_seq.append(h_t.unsqueeze(1))

        if self.return_sequences:
            output_seq = torch.cat(output_seq, dim=1)
            return output_seq
        else:
            return h_t


if __name__ == "__main__":
    # make a plot of the circuit
    n_qubits = 7
    enc = torch.randn(n_qubits)
    weights = torch.randn(4, n_qubits, 3)
    weights_ent = torch.randn(4, n_qubits)
    QGRU_cell = QGRU(3, 32, n_qubits=n_qubits, n_qlayers=2)

    import matplotlib.pyplot as plt

    qml.draw_mpl(QGRU_cell.qlayer_reset)(enc, weights, weights_ent)
    plt.show()
