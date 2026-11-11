"""
PennyLane circuit factories used by the QNN models.

Each factory returns a ``qml.qnn.TorchLayer``. The circuits are unchanged from
the original implementation; only construction-time side effects (plt.show,
saving figures, printing specs) were removed. Use ``draw_circuit`` to visualize.
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import pennylane as qml
import torch


def make_quantum_layer(
    n_qubits: int, n_layers: int, q_out: int, diff_method: str = "best"
):
    """
    Quantum feature extractor with:
      - data re-uploading (inputs injected each layer),
      - alternating entanglement (ring on even layers, ladder/pairing on odd),
      - measurements in X, Y, Z per qubit (then ZZ correlators if more outputs needed).

    Returns a qml.qnn.TorchLayer that accepts shape [batch, n_qubits] and returns [batch, q_out].
    """
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def circuit(inputs, weights):
        # inputs: vector length n_qubits (one shot / one sample)
        # initial encoding (can be small — we re-upload in each layer)
        for i in range(n_qubits):
            qml.RY(inputs[i], wires=i)

        # variational blocks with data re-uploading and alternating entanglers
        for l in range(n_layers):
            # parametric single-qubit rotations (trainable)
            for i in range(n_qubits):
                # Rot is expressive (3 params per qubit)
                qml.Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], wires=i)

            # alternating entanglement:
            if (l % 2) == 0:
                # even layer: ring entangler 0-1,1-2,...,n-1-0
                for i in range(n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                qml.CNOT(wires=[n_qubits - 1, 0])
            else:
                # odd layer: ladder / pair entangler (0-1,2-3,4-5,...). wrap last if odd count
                i = 0
                while i + 1 < n_qubits:
                    qml.CNOT(wires=[i, i + 1])
                    i += 2
                if n_qubits % 2 == 1:
                    # connect last qubit with qubit 0 to avoid isolation
                    qml.CNOT(wires=[n_qubits - 1, 0])

            # data re-uploading: re-inject the classical inputs (as small rotations)
            for i in range(n_qubits):
                qml.RZ(
                    inputs[i] * 0.5, wires=i
                )  # small extra encoding in a different axis

        # build outputs: X, Y, Z per qubit (ordered per qubit)
        outputs = []
        for i in range(n_qubits):
            outputs.append(qml.expval(qml.PauliX(i)))
            outputs.append(qml.expval(qml.PauliY(i)))
            outputs.append(qml.expval(qml.PauliZ(i)))

        # if more outputs required than 3*n_qubits, add ZZ correlators
        base = 3 * n_qubits
        if q_out > base:
            extra_needed = q_out - base
            k = 0
            while k < extra_needed:
                a = k % n_qubits
                b = (a + 1) % n_qubits
                outputs.append(qml.expval(qml.PauliZ(a) @ qml.PauliZ(b)))
                k += 1

        # return only up to q_out features (if caller set q_out smaller)
        return outputs[:q_out]

    # Tell TorchLayer how big the trainable tensor "weights" is
    weight_shapes = {"weights": (n_layers, n_qubits, 3)}
    qlayer = qml.qnn.TorchLayer(circuit, weight_shapes)
    return qlayer


def make_quantum_layer_52_to_8(
    n_qubits: int = 8, n_layers: int = 7, q_out: int = 24, diff_method: str = "best"
):
    """
    Quantum layer for 52 features using 8 qubits and 7 layers.
      - Splits 52 features into 7 chunks of 8 (pads last if needed).
      - Each chunk is encoded at its corresponding layer.
      - Each layer: Rot trainables + alternating entanglement + data re-uploading.
      - Measurements: X,Y,Z per qubit, plus ZZ correlators if needed.

    Maximum number of outputs with 8 qubits is 3*8 + (8*7)/2 = 52.
    Or more generally: 3*n_qubits + n_qubits*(n_qubits-1)/2.
    """

    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def circuit(inputs, weights):
        # inputs: vector length 52
        # pad to multiple of n_qubits
        pad_len = math.ceil(len(inputs) / n_qubits) * n_qubits - len(inputs)
        padded = torch.cat([inputs, torch.zeros(pad_len, device=inputs.device)])

        # reshape into (n_layers, n_qubits)
        chunks = padded.reshape(n_layers, n_qubits)

        for l in range(n_layers):
            # data encoding for this chunk
            for i in range(n_qubits):
                qml.RY(chunks[l, i], wires=i)

            # variational rotations
            for i in range(n_qubits):
                qml.Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], wires=i)

            # alternating entanglement
            if (l % 2) == 0:
                for i in range(n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                qml.CNOT(wires=[n_qubits - 1, 0])
            else:
                i = 0
                while i + 1 < n_qubits:
                    qml.CNOT(wires=[i, i + 1])
                    i += 2
                if n_qubits % 2 == 1:
                    qml.CNOT(wires=[n_qubits - 1, 0])

            # optional re-upload: inject features again via small Z-rotations
            for i in range(n_qubits):
                qml.RZ(chunks[l, i] * 0.5, wires=i)

        # build outputs
        # outputs = []
        # for i in range(n_qubits):
        #     outputs.append(qml.expval(qml.PauliX(i)))
        #     outputs.append(qml.expval(qml.PauliY(i)))
        #     outputs.append(qml.expval(qml.PauliZ(i)))
        #
        # base = 3 * n_qubits
        # if q_out > base:
        #     extra_needed = q_out - base
        #     k = 0
        #     while k < extra_needed:
        #         a = k % n_qubits
        #         b = (a + 1) % n_qubits
        #         outputs.append(qml.expval(qml.PauliZ(a) @ qml.PauliZ(b)))
        #         k += 1
        outputs = []
        # 1. single-qubit Pauli X,Y,Z
        n_outputs = 0
        for i in range(n_qubits):  # this is ugly ...
            outputs.append(qml.expval(qml.PauliX(i)))
            n_outputs += 1
            if n_outputs >= q_out:  # don't compute more than needed
                return outputs[:q_out]
            outputs.append(qml.expval(qml.PauliY(i)))
            n_outputs += 1
            if n_outputs >= q_out:  # don't compute more than needed
                return outputs[:q_out]
            outputs.append(qml.expval(qml.PauliZ(i)))
            n_outputs += 1
            if n_outputs >= q_out:  # don't compute more than needed
                return outputs[:q_out]

        # 2. all unique ZZ correlators
        if n_outputs >= q_out:  # don't compute more than needed
            return outputs[:q_out]
        for a in range(n_qubits):
            for b in range(a + 1, n_qubits):
                outputs.append(qml.expval(qml.PauliZ(a) @ qml.PauliZ(b)))
                n_outputs += 1
                if n_outputs >= q_out:  # don't compute more than needed
                    return outputs[:q_out]

        return outputs[:q_out]

    weight_shapes = {"weights": (n_layers, n_qubits, 3)}
    qlayer = qml.qnn.TorchLayer(circuit, weight_shapes)
    return qlayer


def make_time_series_quantum_layer_01(
    n_qubits: int = 8,
    input_length: int = 51,
    diff_method: str = "best",
):
    """
    Quantum layer for time series data using 8 qubits.
    Half of the qubits are designated as "data qubits" and the other half as "memory qubits".
    The time series is split into chunks of 4 (matching the number of data qubits).
    For each chunk:
    - The chunk is encoded into the data qubits via Ry rotations.
    - A Rot gate is applied to all qubits (data + memory).
    - The data qubits are entangled in a ring using CNOT gates.
    - Data re-uploading is performed with small Rz rotations on the data qubits.
    - Another Rot gate is applied to the data qubits.
    - The data qubits are entangled with the memory qubits using CRY gates (one per data-memory pair).
    - The memory qubits are entangled in a ring using CNOT gates.
    This process is repeated for all chunks.
    Finally, measurements are performed to produce the output features.
    Always 52 outputs for 8 qubits and other n_qubits is not tested and probably won't work.

    Known quirks (kept for checkpoint compatibility):
      - the second Rot on the data qubits re-uses the SAME weights[l, i] as the first one.
      - "memory_entangles" has shape (n_layers, len(data_pairs)); this only matches the
        number of memory qubits because both are 4 for n_qubits=8.
    """

    dev = qml.device("default.qubit", wires=n_qubits)
    q_out = 52

    chunksize = 4  # half of n_qubits
    # how many layers do we need to encode the full input?
    n_layers = math.ceil(input_length / chunksize)
    data_qubits = list(range(chunksize))
    memory_qubits = list(range(chunksize, n_qubits))

    data_pairs = [(0, 1), (1, 2), (2, 3), (0, 2)]

    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def circuit(inputs, weights, phi, reupload_scale, data_entangles, memory_entangles):
        # inputs: vector length 52
        # pad to multiple of n_qubits
        pad_len = math.ceil(len(inputs) / chunksize) * chunksize - len(inputs)
        padded = torch.cat([inputs, torch.zeros(pad_len, device=inputs.device)])

        # reshape into (n_layers, n_qubits)
        chunks = padded.reshape(n_layers, chunksize)

        ##### main circuit part ####
        for l in range(n_layers):
            for i in data_qubits:
                qml.RY(chunks[l, i], wires=i)

            for i in data_qubits + memory_qubits:
                qml.Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], wires=i)

            # entangle data qubits in a ring
            # for i in range(len(data_qubits) - 1):
            #     qml.CNOT(wires=[data_qubits[i], data_qubits[i + 1]])
            # qml.CNOT(wires=[data_qubits[-1], data_qubits[0]])
            for p_idx, (a, b) in enumerate(data_pairs):
                qml.IsingZZ(data_entangles[l, p_idx], wires=[a, b])

            # data re-uploading
            for i in data_qubits:
                qml.RZ(chunks[l, i] * reupload_scale[l, i], wires=i)

            for i in data_qubits:
                qml.Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], wires=i)

            qml.Barrier(wires=data_qubits, only_visual=True)

            # entangle data qubits with memory qubits, make angle learnable parameter
            # for i in range(len(data_qubits)):
            #     qml.CRY(wires=[data_qubits[i], memory_qubits[i]], phi=phi[l, i])
            for i, dq in enumerate(data_qubits):
                for j, mq in enumerate(memory_qubits):
                    qml.CRY(phi[l, i, j], wires=[dq, mq])

            # entangle memory qubits in a ring with IsingZZ
            # for i in range(len(memory_qubits) - 1):
            #     qml.CNOT(wires=[memory_qubits[i], memory_qubits[i + 1]])
            # qml.CNOT(wires=[memory_qubits[-1], memory_qubits[0]])
            for i in range(len(memory_qubits)):
                qml.IsingZZ(
                    memory_entangles[l, i],
                    wires=[
                        memory_qubits[i],
                        memory_qubits[(i + 1) % len(memory_qubits)],
                    ],
                )

            qml.Barrier(wires=data_qubits + memory_qubits, only_visual=True)

        # done with most of the circuit, now just read out
        outputs = []
        # 1. single-qubit Pauli X,Y,Z
        n_outputs = 0
        for i in range(n_qubits):  # this is ugly ...
            outputs.append(qml.expval(qml.PauliX(i)))
            n_outputs += 1
            outputs.append(qml.expval(qml.PauliY(i)))
            n_outputs += 1
            outputs.append(qml.expval(qml.PauliZ(i)))
            n_outputs += 1

        # 2. all unique ZZ correlators
        for a in range(n_qubits):
            for b in range(a + 1, n_qubits):
                outputs.append(qml.expval(qml.PauliZ(a) @ qml.PauliZ(b)))
                n_outputs += 1

        return outputs  # [52]

    weight_shapes = {
        "weights": (n_layers, n_qubits, 3),
        "phi": (
            n_layers,
            len(data_qubits),
            len(memory_qubits),
        ),  # one CRY angle per data→memory pair
        "reupload_scale": (
            n_layers,
            len(data_qubits),
        ),  # one scale factor per data qubit
        "data_entangles": (n_layers, len(data_pairs)),
        "memory_entangles": (n_layers, len(data_pairs)),
    }
    qlayer = qml.qnn.TorchLayer(circuit, weight_shapes)
    return qlayer


def make_time_series_quantum_layer_02(
    n_qubits: int = 7,
    input_length: int = 7,
    input_channels: int = 4,
    diff_method: str = "best",
):
    """
    Very different model. Takes input of shape [4, 7], where 4 is the channel dim and 7 is the length.
    Every time step is encoded separately, but because there are 4 channels, we can encode 4 values at once.
    Output dim: 3 * n_qubits + n_qubits * (n_qubits - 1) / 2 (X, Y, Z per qubit and all ZZ pairs).

    Known quirks (kept for checkpoint compatibility):
      - the second Rot on the data qubits re-uses the SAME weights[l, i] as the first one.
      - "memory_entangles" has shape (input_length, 4) but only the first
        n_qubits - input_channels entries per step are used.
    """

    dev = qml.device("default.qubit", wires=n_qubits)

    data_qubits = list(range(input_channels))
    memory_qubits = list(range(input_channels, n_qubits))
    data_pairs = [(0, 1), (1, 2), (2, 3), (3, 0)]

    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def circuit(inputs, weights, phi, reupload_scale, data_entangles, memory_entangles):
        inputs = inputs.reshape(input_channels, input_length)

        ##### main circuit part ####
        for l in range(input_length):
            # upload data
            for i in data_qubits:
                qml.RY(inputs[i, l], wires=i)

            for i in data_qubits + memory_qubits:
                qml.Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], wires=i)

            # ring entanglement
            for p_idx, (a, b) in enumerate(data_pairs):
                qml.IsingZZ(data_entangles[l, p_idx], wires=[a, b])

            # data re-uploading
            for i in data_qubits:
                qml.RZ(inputs[i, l] * reupload_scale[l, i], wires=i)

            for i in data_qubits:
                qml.Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], wires=i)

            qml.Barrier(wires=data_qubits, only_visual=True)

            # couple data qubits with memory qubits
            for i, dq in enumerate(data_qubits):
                for j, mq in enumerate(memory_qubits):
                    # qml.CRY(phi[i, j], wires=[dq, mq])
                    qml.IsingZZ(phi[l, i, j], wires=[dq, mq])

            for i in range(len(memory_qubits)):
                qml.IsingZZ(
                    memory_entangles[l, i],
                    wires=[
                        memory_qubits[i],
                        memory_qubits[(i + 1) % len(memory_qubits)],
                    ],
                )

            qml.Barrier(wires=data_qubits + memory_qubits, only_visual=True)

        # done with most of the circuit, now just read out
        outputs = []
        # 1. single-qubit Pauli X,Y,Z
        for i in range(n_qubits):  # this is ugly ...
            outputs.append(qml.expval(qml.PauliX(i)))
            outputs.append(qml.expval(qml.PauliY(i)))
            outputs.append(qml.expval(qml.PauliZ(i)))

        # 2. all unique ZZ correlators
        for a in range(n_qubits):
            for b in range(a + 1, n_qubits):
                outputs.append(qml.expval(qml.PauliZ(a) @ qml.PauliZ(b)))

        return outputs  # [52]

    weight_shapes = {
        "weights": (input_length, n_qubits, 3),
        "phi": (
            input_length,
            len(data_qubits),
            len(memory_qubits),
        ),  # one CRY angle per data→memory pair
        "reupload_scale": (
            input_length,
            len(data_qubits),
        ),  # one scale factor per data qubit
        "data_entangles": (input_length, len(data_pairs)),
        "memory_entangles": (input_length, len(data_pairs)),
    }
    qlayer = qml.qnn.TorchLayer(circuit, weight_shapes)
    return qlayer


def draw_circuit(qlayer, inputs, path=None, max_length=60):
    """
    Draw the circuit of a TorchLayer with its current weights.
    If ``path`` is given, save figure(s) there (suffix _{i} for multiple pages), else plt.show().
    """
    weights = {k: v.detach() for k, v in qlayer.qnode_weights.items()}
    figs = qml.draw_mpl(qlayer.qnode, max_length=max_length)(inputs, **weights)
    figs = figs if isinstance(figs, list) else [figs]
    for i, (fig, _ax) in enumerate(figs):
        if path is None:
            plt.show()
        else:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(p.with_name(f"{p.stem}_{i}{p.suffix}"))
    return figs
