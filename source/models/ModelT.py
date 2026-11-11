"""
Backwards-compatibility shim for the temperature-only model. See source.models.classical
(CNNTimeSeriesRegressorT) and source.models.lit (ModelT_Lit).

Do not delete: checkpoints pickle ``source.models.ModelT.CNNTimeSeriesRegressorT``.
"""

from source.models.classical import CNNTimeSeriesRegressorT  # noqa: F401
from source.models.common import ModelOutput, NLLLossMultivariate  # noqa: F401
from source.models.lit import ModelT_Lit  # noqa: F401
from source.models.registry import model_registry  # noqa: F401
