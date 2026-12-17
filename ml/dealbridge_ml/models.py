"""Model factories for the offline DealBridge P4.1c training pipeline.

This module is offline / build-time Python only. It provides conservative,
deterministic, single-threaded baselines for the three model families requested
by P4.1c:

* L2-regularised Logistic Regression;
* a shallow Random Forest with a minimum leaf size;
* a shallow, low-learning-rate XGBoost classifier.

The hyperparameters are deliberately conservative initial values. There is no
automatic hyperparameter search here, and no claim is made that these defaults
are tuned or production-quality.

Preprocessing is kept separate from the estimators (see
:mod:`dealbridge_ml.preprocess`) and must be fitted on training rows only by the
caller. The XGBoost dependency is imported lazily so Logistic Regression and
Random Forest remain usable, and testable, when XGBoost has not been installed.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .preprocess import EXPECTED_OUTPUT_DIMENSION

# Fixed default seed recorded in run provenance. Callers may pass another seed,
# but the value is always stored in the manifest and in model hyperparameters.
DEFAULT_RANDOM_SEED = 42

# Stable model registry order. Reports and deterministic tie-breaking use this
# order/name so runs are reproducible.
MODEL_ORDER = ("logistic_regression", "random_forest", "xgboost")

# Conservative initial hyperparameters. No hyperparameter search is performed.
# Notes:
# * Logistic Regression uses scikit-learn's L2 regularization with C=1.0.
# * Random Forest uses a bounded forest (200 trees), depth 6 and leaf size 5.
# * XGBoost uses shallow depth 3, learning rate 0.05 and 100 estimators.
# * Every estimator is configured single-threaded and seeded for repeatability.
MODEL_HYPERPARAMETERS: dict[str, dict[str, Any]] = {
    "logistic_regression": {
        "C": 1.0,
        "solver": "lbfgs",
        "max_iter": 1000,
        "tol": 1e-4,
        "fit_intercept": True,
        "class_weight": None,
        "random_state": DEFAULT_RANDOM_SEED,
    },
    "random_forest": {
        "n_estimators": 200,
        "criterion": "gini",
        "max_depth": 6,
        "min_samples_split": 2,
        "min_samples_leaf": 5,
        "max_features": "sqrt",
        "bootstrap": True,
        "class_weight": None,
        "n_jobs": 1,
        "random_state": DEFAULT_RANDOM_SEED,
    },
    "xgboost": {
        "n_estimators": 100,
        "max_depth": 3,
        "learning_rate": 0.05,
        "min_child_weight": 1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "n_jobs": 1,
        "random_state": DEFAULT_RANDOM_SEED,
        "verbosity": 0,
    },
}

MODEL_LIBRARIES = {
    "logistic_regression": "scikit-learn.linear_model.LogisticRegression",
    "random_forest": "scikit-learn.ensemble.RandomForestClassifier",
    "xgboost": "xgboost.XGBClassifier",
}

# Threading is explicit: tree models use n_jobs=1 (single worker); the
# Logistic Regression lbfgs solver is deterministic and single-threaded in
# scikit-learn 1.9, where n_jobs is deprecated and has no effect.
MODEL_THREAD_CONFIGURATION = {
    "logistic_regression": "single-threaded lbfgs solver configuration (n_jobs not applicable)",
    "random_forest": "n_jobs=1",
    "xgboost": "n_jobs=1",
}


class ModelError(ValueError):
    """Base class for model construction and prediction contract errors."""


class MissingDependencyError(ModelError):
    """Raised when an optional model dependency has not been installed."""


class ModelOutputError(ModelError):
    """Raised when model predictions violate the probability contract."""


def _validate_seed(seed: Any) -> int:
    if type(seed) is not int or seed < 0:
        raise ModelError("seed must be a non-negative integer.")
    return seed


def get_model_hyperparameters(
    model_name: str,
    *,
    seed: int = DEFAULT_RANDOM_SEED,
) -> dict[str, Any]:
    """Return a copy of the fixed hyperparameters for a model family.

    The returned dictionary includes the requested seed as ``random_state`` so
    it can be written directly into the reproducibility manifest.
    """
    if model_name not in MODEL_HYPERPARAMETERS:
        raise ModelError(
            f"unknown model {model_name!r}; expected one of: {', '.join(MODEL_ORDER)}."
        )
    validated_seed = _validate_seed(seed)
    params = deepcopy(MODEL_HYPERPARAMETERS[model_name])
    params["random_state"] = validated_seed
    return params


def get_model_config(
    model_name: str,
    *,
    seed: int = DEFAULT_RANDOM_SEED,
) -> dict[str, Any]:
    """Return serializable configuration metadata for one model family."""
    if model_name not in MODEL_HYPERPARAMETERS:
        raise ModelError(
            f"unknown model {model_name!r}; expected one of: {', '.join(MODEL_ORDER)}."
        )
    return {
        "model_name": model_name,
        "library": MODEL_LIBRARIES[model_name],
        "hyperparameters": get_model_hyperparameters(model_name, seed=seed),
        "single_threaded": True,
        "thread_configuration": MODEL_THREAD_CONFIGURATION[model_name],
        "hyperparameter_search": "none",
    }


def xgboost_available() -> bool:
    """Return whether the optional ``xgboost`` package can be imported."""
    try:
        import xgboost  # noqa: F401
    except ImportError:
        return False
    return True


def build_model(model_name: str, *, seed: int = DEFAULT_RANDOM_SEED) -> Any:
    """Construct one estimator with fixed conservative hyperparameters.

    No fitting happens here. XGBoost is imported only when that factory is
    requested; if it is absent, :class:`MissingDependencyError` is raised with
    an explicit message instead of attempting an installation.
    """
    if model_name not in MODEL_HYPERPARAMETERS:
        raise ModelError(
            f"unknown model {model_name!r}; expected one of: {', '.join(MODEL_ORDER)}."
        )
    validated_seed = _validate_seed(seed)
    params = get_model_hyperparameters(model_name, seed=validated_seed)

    if model_name == "logistic_regression":
        return LogisticRegression(**params)

    if model_name == "random_forest":
        return RandomForestClassifier(**params)

    # XGBoost is deliberately imported lazily. P4.1c does not install any
    # dependency automatically.
    try:
        import xgboost
    except ImportError as error:
        raise MissingDependencyError(
            "XGBoost model requires the optional 'xgboost' package, which is not "
            "installed in this environment. No dependency was installed "
            "automatically; install and pin an approved version before training "
            "the XGBoost model."
        ) from error

    xgboost_classifier = getattr(xgboost, "XGBClassifier", None)
    if xgboost_classifier is None:  # pragma: no cover - defensive check
        raise MissingDependencyError(
            "The installed 'xgboost' package does not expose XGBClassifier."
        )
    return xgboost_classifier(**params)


def _validate_feature_matrix(features: Any) -> np.ndarray:
    matrix = np.asarray(features)
    if matrix.ndim != 2:
        raise ModelOutputError(
            f"model input must be a 2-D feature matrix, got shape {matrix.shape}."
        )
    if matrix.shape[1] != EXPECTED_OUTPUT_DIMENSION:
        raise ModelOutputError(
            f"model input must have {EXPECTED_OUTPUT_DIMENSION} columns, got "
            f"{matrix.shape[1]}."
        )
    if not np.issubdtype(matrix.dtype, np.number):
        raise ModelOutputError("model input must contain numeric feature values.")
    if not np.all(np.isfinite(matrix)):
        raise ModelOutputError("model input contains non-finite values.")
    return matrix


def predict_late_probabilities(model: Any, features: Any) -> np.ndarray:
    """Return calibrated-format probabilities for the positive ``isLate`` class.

    The positive class is always ``1`` (late delivery). The helper validates:

    * the input matrix is 2-D with exactly 22 feature columns;
    * ``classes_`` is exactly ``[0, 1]`` in that order, so the positive column
      is unambiguous;
    * ``predict_proba`` returns an ``(n_samples, 2)`` array;
    * every probability is finite and within ``[0, 1]``.

    Any violation raises :class:`ModelOutputError` so the orchestrator can mark
    the model ineligible instead of silently reporting a zero metric.
    """
    matrix = _validate_feature_matrix(features)
    classes = getattr(model, "classes_", None)
    if classes is None:
        raise ModelOutputError("trained model does not expose classes_.")
    class_list = [int(value) for value in np.asarray(classes).ravel()]
    if class_list != [0, 1]:
        raise ModelOutputError(
            f"model classes_ must be ordered [0, 1] with positive class 1; got "
            f"{class_list}."
        )

    predict_proba = getattr(model, "predict_proba", None)
    if not callable(predict_proba):
        raise ModelOutputError("trained model does not expose predict_proba().")

    raw = np.asarray(predict_proba(matrix), dtype=np.float64)
    expected_shape = (matrix.shape[0], 2)
    if raw.shape != expected_shape:
        raise ModelOutputError(
            f"predict_proba output must have shape {expected_shape}; got {raw.shape}."
        )
    probabilities = raw[:, 1]
    if not np.all(np.isfinite(probabilities)):
        raise ModelOutputError("predicted late probabilities contain non-finite values.")
    if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
        raise ModelOutputError("predicted late probabilities must lie within [0, 1].")
    return probabilities


__all__ = [
    "DEFAULT_RANDOM_SEED",
    "MODEL_HYPERPARAMETERS",
    "MODEL_LIBRARIES",
    "MODEL_ORDER",
    "MODEL_THREAD_CONFIGURATION",
    "MissingDependencyError",
    "ModelError",
    "ModelOutputError",
    "build_model",
    "get_model_config",
    "get_model_hyperparameters",
    "predict_late_probabilities",
    "xgboost_available",
]
