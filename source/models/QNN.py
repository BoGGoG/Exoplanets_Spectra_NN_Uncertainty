"""
Backwards-compatibility shim. The code now lives in:
  source.models.quantum         (QNN_* models, InputAttention, AttnSkip)
  source.models.quantum_layers  (PennyLane circuit factories)

Do not delete: checkpoints pickle class paths like ``source.models.QNN.QNN_07``.
"""

from source.models.common import ModelOutput  # noqa: F401
from source.models.quantum import (  # noqa: F401
    AttnSkip,
    InputAttention,
    QNN_01,
    QNN_02,
    QNN_03,
    QNN_04,
    QNN_05,
    QNN_05_NoQ,
    QNN_06,
    QNN_06_NoSigma,
    QNN_07,
    QNN_07_NoQ,
    QNN_07_NoSigma_NoQ,
    QNN_NoQ,
)
from source.models.quantum_layers import (  # noqa: F401
    make_quantum_layer,
    make_quantum_layer_52_to_8,
    make_time_series_quantum_layer_01,
    make_time_series_quantum_layer_02,
)
