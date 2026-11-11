import warnings

import torch

from source.models.QGRU import QGRU


def _qgru():
    torch.manual_seed(0)
    return QGRU(input_size=3, hidden_size=4, n_qubits=3, n_qlayers=2, return_sequences=False)


def test_quantum_weights_are_registered_and_get_gradients():
    q = _qgru()
    names = [n for n, _ in q.named_parameters()]
    assert any(n.startswith("vqc_") for n in names)
    out = q(torch.randn(2, 5, 3))
    out.sum().backward()
    assert q.vqc_update.weights.grad is not None
    assert q.vqc_update.weights.grad.abs().sum() > 0


def test_legacy_state_dict_without_vqc_loads_with_warning():
    q = _qgru()
    legacy = {k: v for k, v in q.state_dict().items() if not k.startswith("vqc_")}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        q.load_state_dict(legacy)  # strict=True must still succeed
    assert any("VQC" in str(x.message) for x in w)
