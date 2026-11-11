"""
Backwards-compatibility shim. The code now lives in:
  source.models.common     (ModelOutput, NLLLossMultivariate, building blocks)
  source.models.classical  (Model_01/02/03, CNNTimeSeriesRegressor[T])
  source.models.lit        (Lightning wrappers)
  source.plotting          (test plots)

Do not delete: checkpoints pickle class paths like
``source.models.Model01.CNNTimeSeriesRegressor``.
"""

from source.models.classical import (  # noqa: F401
    CNNTimeSeriesRegressor,
    Model_01,
    Model_02,
    Model_03,
)
from source.models.common import ModelOutput, NLLLossMultivariate, activations  # noqa: F401
from source.models.lit import (  # noqa: F401
    Model_Lit,
    Model_with_Uncertainty_Lit,
    Model_without_Uncertainty_Lit,
)
from source.models.registry import model_registry  # noqa: F401
from source.plotting import (  # noqa: F401
    plot_errors_means_and_stds,
    plot_indiv_losses_hists,
    plot_indiv_losses_hists_per_variable,
    plot_indiv_values,
    plot_std_vs_pred_std,
    plot_true_vs_pred,
)
