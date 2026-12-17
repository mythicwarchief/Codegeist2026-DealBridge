"""Model factory and probability-contract tests for P4.1c.

All matrices here are small deterministic synthetic arrays used only to verify
factory configuration and output validation. They are not training evidence.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from dealbridge_ml import models  # noqa: E402
from dealbridge_ml.models import (  # noqa: E402
    DEFAULT_RANDOM_SEED,
    MODEL_HYPERPARAMETERS,
    MODEL_ORDER,
    MissingDependencyError,
    ModelError,
    ModelOutputError,
    build_model,
    get_model_config,
    get_model_hyperparameters,
    predict_late_probabilities,
)
from dealbridge_ml.preprocess import EXPECTED_OUTPUT_DIMENSION  # noqa: E402


def synthetic_matrix(n_rows: int = 24, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n_rows, EXPECTED_OUTPUT_DIMENSION)).astype(np.float32)


def synthetic_labels(n_rows: int = 24) -> np.ndarray:
    return np.asarray([index % 2 for index in range(n_rows)], dtype=np.int8)


def test_model_factory_configuration_is_conservative_fixed_and_single_threaded():
    assert MODEL_ORDER == ("logistic_regression", "random_forest", "xgboost")
    assert set(MODEL_HYPERPARAMETERS) == set(MODEL_ORDER)

    for name in MODEL_ORDER:
        config = get_model_config(name)
        assert config["model_name"] == name
        assert config["hyperparameter_search"] == "none"
        assert config["single_threaded"] is True
        hyperparameters = config["hyperparameters"]
        assert hyperparameters["random_state"] == DEFAULT_RANDOM_SEED == 42
        assert config["thread_configuration"]
        if name != "logistic_regression":
            assert hyperparameters["n_jobs"] == 1

    logistic = get_model_hyperparameters("logistic_regression")
    assert logistic["C"] == 1.0
    assert logistic["solver"] == "lbfgs"
    assert logistic["max_iter"] == 1000
    assert logistic["tol"] == 1e-4
    assert "n_jobs" not in logistic

    forest = get_model_hyperparameters("random_forest")
    assert forest["n_estimators"] == 200
    assert forest["max_depth"] == 6
    assert forest["min_samples_leaf"] == 5
    assert forest["max_features"] == "sqrt"
    assert forest["bootstrap"] is True

    xgboost = get_model_hyperparameters("xgboost")
    assert xgboost["n_estimators"] == 100
    assert xgboost["max_depth"] == 3
    assert xgboost["learning_rate"] == 0.05
    assert xgboost["subsample"] == 0.8
    assert xgboost["colsample_bytree"] == 0.8
    assert xgboost["objective"] == "binary:logistic"
    assert xgboost["tree_method"] == "hist"


def test_factory_returns_isolated_copies_and_rejects_invalid_arguments():
    first = get_model_hyperparameters("random_forest")
    first["max_depth"] = 99
    second = get_model_hyperparameters("random_forest")
    assert second["max_depth"] == 6

    seeded = get_model_hyperparameters("logistic_regression", seed=7)
    assert seeded["random_state"] == 7

    with pytest.raises(ModelError, match="unknown model"):
        build_model("not_a_model")
    with pytest.raises(ModelError, match="unknown model"):
        get_model_config("not_a_model")
    with pytest.raises(ModelError, match="seed"):
        build_model("logistic_regression", seed=True)
    with pytest.raises(ModelError, match="seed"):
        get_model_hyperparameters("random_forest", seed=-1)


@pytest.mark.parametrize("name", ["logistic_regression", "random_forest"])
def test_probability_output_shape_positive_class_and_fixed_seed_reproducibility(name):
    features = synthetic_matrix()
    labels = synthetic_labels()
    model = build_model(name, seed=DEFAULT_RANDOM_SEED)
    # Construction must not fit the estimator.
    assert not hasattr(model, "classes_")
    model.fit(features, labels)

    probabilities = predict_late_probabilities(model, features)
    assert probabilities.shape == (len(labels),)
    assert np.all(np.isfinite(probabilities))
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))

    second_model = build_model(name, seed=DEFAULT_RANDOM_SEED)
    second_model.fit(features, labels)
    second_probabilities = predict_late_probabilities(second_model, features)
    np.testing.assert_allclose(probabilities, second_probabilities, rtol=0.0, atol=1e-12)


def test_xgboost_factory_config_and_optional_dependency_behavior():
    config = get_model_config("xgboost")
    assert config["library"] == "xgboost.XGBClassifier"

    if not models.xgboost_available():
        with pytest.raises(MissingDependencyError, match="xgboost"):
            build_model("xgboost")
        return

    features = synthetic_matrix()
    labels = synthetic_labels()
    model = build_model("xgboost", seed=42)
    model.fit(features, labels)
    probabilities = predict_late_probabilities(model, features)
    assert probabilities.shape == (len(labels),)
    assert np.all(np.isfinite(probabilities))
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))

    second_model = build_model("xgboost", seed=42)
    second_model.fit(features, labels)
    np.testing.assert_allclose(
        probabilities, predict_late_probabilities(second_model, features), atol=1e-12
    )


class _FakeModel:
    def __init__(self, classes=(0, 1), proba=None):
        self.classes_ = np.asarray(classes)
        self._proba = proba

    def predict_proba(self, features):
        if self._proba is not None:
            return self._proba
        return np.tile([0.25, 0.75], (len(features), 1))


def test_predict_late_probabilities_rejects_invalid_inputs_and_outputs():
    features = synthetic_matrix(4)

    with pytest.raises(ModelOutputError, match="2-D"):
        predict_late_probabilities(_FakeModel(), np.zeros((4,)))
    with pytest.raises(ModelOutputError, match="22 columns"):
        predict_late_probabilities(_FakeModel(), np.zeros((4, 3)))
    with pytest.raises(ModelOutputError, match="non-finite"):
        bad = features.copy()
        bad[0, 0] = np.nan
        predict_late_probabilities(_FakeModel(), bad)

    with pytest.raises(ModelOutputError, match="classes_"):
        predict_late_probabilities(_FakeModel(classes=(1, 0)), features)
    with pytest.raises(ModelOutputError, match="classes_"):
        predict_late_probabilities(_FakeModel(classes=(0,)), features)

    class _NoProba:
        classes_ = np.asarray([0, 1])

    with pytest.raises(ModelOutputError, match="does not expose predict_proba"):
        predict_late_probabilities(_NoProba(), features)

    wrong_shape = _FakeModel(proba=np.zeros((4, 3)))
    with pytest.raises(ModelOutputError, match="shape"):
        predict_late_probabilities(wrong_shape, features)

    non_finite = _FakeModel(proba=np.full((4, 2), np.nan))
    with pytest.raises(ModelOutputError, match="non-finite"):
        predict_late_probabilities(non_finite, features)

    out_of_range = _FakeModel(proba=np.tile([0.0, 1.2], (4, 1)))
    with pytest.raises(ModelOutputError, match=r"\[0, 1\]"):
        predict_late_probabilities(out_of_range, features)
