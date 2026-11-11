"""
Name -> model class registry.

Configs and hparams refer to models by name (e.g. ``model_class = CNNTimeSeriesRegressor``).
Quantum models are imported lazily so that classical-only work does not need to
import PennyLane.
"""

import importlib

_MODEL_LOCATIONS = {
    # classical
    "Model_01": "source.models.classical",
    "Model_02": "source.models.classical",
    "Model_03": "source.models.classical",
    "CNNTimeSeriesRegressor": "source.models.classical",
    "CNNTimeSeriesRegressorT": "source.models.classical",
    # quantum and their ablations
    "QNN_01": "source.models.quantum",
    "QNN_NoQ": "source.models.quantum",
    "QNN_02": "source.models.quantum",
    "QNN_03": "source.models.quantum",
    "QNN_04": "source.models.quantum",
    "QNN_05": "source.models.quantum",
    "QNN_05_NoQ": "source.models.quantum",
    "QNN_06": "source.models.quantum",
    "QNN_06_NoSigma": "source.models.quantum",
    "QNN_07": "source.models.quantum",
    "QNN_07_NoQ": "source.models.quantum",
    "QNN_07_NoSigma_NoQ": "source.models.quantum",
}

# Which Lightning wrapper a model needs by default (overridable via config MODEL.lit_class).
_DEFAULT_LIT = {
    "CNNTimeSeriesRegressorT": "ModelT_Lit",
    "QNN_06_NoSigma": "Model_without_Uncertainty_Lit",
    "QNN_07_NoSigma_NoQ": "Model_without_Uncertainty_Lit",
}


def available_models() -> list[str]:
    return sorted(_MODEL_LOCATIONS)


def get_model_class(name: str):
    try:
        module = importlib.import_module(_MODEL_LOCATIONS[name])
    except KeyError:
        raise KeyError(
            f"Unknown model class '{name}'. Known: {available_models()}. "
            "Add new models to source/models/registry.py."
        ) from None
    return getattr(module, name)


def resolve_model_class(model_class):
    """Accept a class or a registry name."""
    return get_model_class(model_class) if isinstance(model_class, str) else model_class


def get_lit_class(model_class_name: str, lit_class_name: str | None = None):
    """Lightning wrapper class for a model (explicit name wins over the default)."""
    from source.models import lit

    name = lit_class_name or _DEFAULT_LIT.get(
        model_class_name, "Model_with_Uncertainty_Lit"
    )
    return getattr(lit, name)


def register_legacy_main_aliases():
    """
    Some old checkpoints were trained by running a model file directly
    (``python source/models/QNN.py``), so their hparams pickle the model class as
    ``__main__.QNN_05`` etc. Make those names resolvable by putting all model
    classes into ``__main__`` (only names that are not already defined there).
    """
    import sys

    main = sys.modules.get("__main__")
    if main is None:
        return
    for name in _MODEL_LOCATIONS:
        if not hasattr(main, name):
            setattr(main, name, get_model_class(name))


class _LazyRegistry(dict):
    """dict-like ``model_registry`` kept for backwards compatibility (``model_registry[name]``)."""

    def __missing__(self, key):
        return get_model_class(key)

    def __contains__(self, key):
        return key in _MODEL_LOCATIONS


model_registry = _LazyRegistry()
