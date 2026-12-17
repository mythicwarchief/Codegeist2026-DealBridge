"""Binary evaluation metrics for DealBridge P4.1b.

The positive class is always ``label.isLate == True`` (late delivery).

This module uses the locally installed ``numpy`` and ``scikit-learn`` packages.
It does not install anything. If those packages are missing, importing this
module fails with an explicit dependency message.

Metric definitions:

* Average Precision (primary PR-AUC definition): sklearn's
  ``average_precision_score`` (step-wise precision-recall area).
* ROC-AUC: sklearn's ``roc_auc_score``.
* Brier score: sklearn's ``brier_score_loss``.
* Calibration curve: uniform probability bins over ``[0, 1]`` (only non-empty
  bins are returned, with bin counts, mean predicted probability and observed
  fraction of late rows).
* Confusion matrix: requires an explicitly supplied threshold; probability
  ``>= threshold`` predicts late.
* Positive-class prevalence: observed fraction of late rows, the trivial
  prevalence baseline.

Average Precision and ROC-AUC are undefined when ``y_true`` contains a single
class; in that case they return ``None`` with a clear reason instead of zero.
Brier score, calibration bins, confusion matrix and prevalence remain defined.
No threshold is tuned here and no synthetic fixture is treated as model
performance evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable

try:
    import numpy as np
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        confusion_matrix,
        roc_auc_score,
    )
except ImportError as error:  # pragma: no cover - dependencies are installed locally
    raise ImportError(
        "dealbridge_ml.metrics requires numpy and scikit-learn, which are listed "
        "in ml/requirements.txt and were already present in the local environment "
        "(numpy==2.5.3, scikit-learn==1.9.0). No dependency was installed automatically."
    ) from error


@dataclass(frozen=True)
class MetricResult:
    """A scalar metric value, or ``None`` with a reason when undefined."""

    value: float | None
    reason: str | None = None

    def to_dict(self) -> dict[str, float | None | str]:
        return {"value": self.value, "reason": self.reason}


def _as_list(values: Any, name: str) -> list[Any]:
    if isinstance(values, (str, bytes, dict)):
        raise ValueError(f"{name} must be a sequence of binary labels or probabilities.")
    try:
        return list(values)
    except TypeError as error:
        raise ValueError(f"{name} must be a sequence.") from error


def validate_labels(y_true: Iterable[Any]) -> np.ndarray:
    """Validate binary labels and return a 1-D int8 array of 0/1 values."""
    values = _as_list(y_true, "y_true")
    if not values:
        raise ValueError("y_true must not be empty.")
    labels: list[int] = []
    for index, value in enumerate(values):
        if isinstance(value, (bool, np.bool_)):
            labels.append(int(bool(value)))
        elif (
            isinstance(value, (int, np.integer))
            and not isinstance(value, bool)
            and int(value) in (0, 1)
        ):
            labels.append(int(value))
        else:
            raise ValueError(
                f"y_true[{index}] must be a boolean or integer 0/1; got {value!r}."
            )
    return np.asarray(labels, dtype=np.int8)


def validate_probabilities(y_prob: Iterable[Any], expected_length: int) -> np.ndarray:
    """Validate probabilities are finite numbers in ``[0, 1]``."""
    values = _as_list(y_prob, "y_prob")
    if len(values) != expected_length:
        raise ValueError(
            f"y_true and y_prob must have equal length ({expected_length} != {len(values)})."
        )
    probabilities: list[float] = []
    for index, value in enumerate(values):
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise ValueError(f"y_prob[{index}] must be a numeric probability; got {value!r}.")
        probability = float(value)
        if not math.isfinite(probability):
            raise ValueError(f"y_prob[{index}] must be finite; got {value!r}.")
        if probability < 0.0 or probability > 1.0:
            raise ValueError(
                f"y_prob[{index}] must be within [0, 1]; got {probability!r}."
            )
        probabilities.append(probability)
    return np.asarray(probabilities, dtype=np.float64)


def _validated_inputs(y_true: Iterable[Any], y_prob: Iterable[Any]) -> tuple[np.ndarray, np.ndarray]:
    labels = validate_labels(y_true)
    probabilities = validate_probabilities(y_prob, len(labels))
    return labels, probabilities


def _single_class_reason(labels: np.ndarray, metric_name: str) -> str | None:
    classes = np.unique(labels)
    if classes.size >= 2:
        return None
    present = "late (1)" if int(classes[0]) == 1 else "on-time (0)"
    return (
        f"{metric_name} is undefined when y_true contains a single class "
        f"({present}; n={len(labels)})."
    )


def _average_precision_validated(labels: np.ndarray, probabilities: np.ndarray) -> MetricResult:
    reason = _single_class_reason(labels, "average precision")
    if reason is not None:
        return MetricResult(value=None, reason=reason)
    return MetricResult(value=float(average_precision_score(labels, probabilities)))


def _roc_auc_validated(labels: np.ndarray, probabilities: np.ndarray) -> MetricResult:
    reason = _single_class_reason(labels, "ROC-AUC")
    if reason is not None:
        return MetricResult(value=None, reason=reason)
    return MetricResult(value=float(roc_auc_score(labels, probabilities)))


def _brier_score_validated(labels: np.ndarray, probabilities: np.ndarray) -> MetricResult:
    # Brier score is defined even for a single-class label vector.
    return MetricResult(value=float(brier_score_loss(labels, probabilities)))


def average_precision(y_true: Iterable[Any], y_prob: Iterable[Any]) -> MetricResult:
    """Return Average Precision (the primary PR-AUC definition)."""
    labels, probabilities = _validated_inputs(y_true, y_prob)
    return _average_precision_validated(labels, probabilities)


def roc_auc(y_true: Iterable[Any], y_prob: Iterable[Any]) -> MetricResult:
    """Return ROC-AUC, or null with a reason for single-class labels."""
    labels, probabilities = _validated_inputs(y_true, y_prob)
    return _roc_auc_validated(labels, probabilities)


def brier_score(y_true: Iterable[Any], y_prob: Iterable[Any]) -> MetricResult:
    """Return the Brier score (mean squared error of probabilities)."""
    labels, probabilities = _validated_inputs(y_true, y_prob)
    return _brier_score_validated(labels, probabilities)


def _validate_n_bins(n_bins: Any) -> int:
    if type(n_bins) is not int or n_bins < 1:
        raise ValueError("n_bins must be a positive integer.")
    return n_bins


def _calibration_curve_validated(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    n_bins: int,
) -> list[dict[str, float | int]]:
    points: list[dict[str, float | int]] = []
    for bin_index in range(n_bins):
        lower = bin_index / n_bins
        upper = (bin_index + 1) / n_bins
        if bin_index == n_bins - 1:
            # The final bin includes probability exactly 1.0.
            mask = (probabilities >= lower) & (probabilities <= upper)
        else:
            mask = (probabilities >= lower) & (probabilities < upper)
        count = int(np.count_nonzero(mask))
        if count == 0:
            continue
        points.append(
            {
                "bin_index": bin_index,
                "bin_lower": float(lower),
                "bin_upper": float(upper),
                "count": count,
                "mean_predicted": float(np.mean(probabilities[mask])),
                "fraction_positive": float(np.mean(labels[mask])),
            }
        )
    return points


def calibration_curve(
    y_true: Iterable[Any],
    y_prob: Iterable[Any],
    *,
    n_bins: int = 10,
) -> list[dict[str, float | int]]:
    """Return uniform-width calibration bins over ``[0, 1]``.

    Empty bins are omitted. Each point reports the bin range, row count, mean
    predicted probability and observed fraction of positive (late) rows.
    """
    labels, probabilities = _validated_inputs(y_true, y_prob)
    validated_bins = _validate_n_bins(n_bins)
    return _calibration_curve_validated(labels, probabilities, n_bins=validated_bins)


def _validate_threshold(threshold: Any) -> float:
    if isinstance(threshold, (bool, np.bool_)) or not isinstance(
        threshold, (int, float, np.integer, np.floating)
    ):
        raise ValueError("threshold must be a finite number in [0, 1].")
    value = float(threshold)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError("threshold must be a finite number in [0, 1].")
    return value


def confusion_matrix_at_threshold(
    y_true: Iterable[Any],
    y_prob: Iterable[Any],
    *,
    threshold: float,
) -> dict[str, Any]:
    """Return confusion matrix counts using an explicitly supplied threshold.

    Rows with ``probability >= threshold`` are predicted positive (late).
    """
    threshold_value = _validate_threshold(threshold)
    labels, probabilities = _validated_inputs(y_true, y_prob)
    predictions = (probabilities >= threshold_value).astype(np.int8)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = (
        int(value) for value in matrix.ravel()
    )
    return {
        "threshold": threshold_value,
        "prediction_rule": "probability >= threshold",
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_positive": true_positive,
        "predicted_positive": false_positive + true_positive,
        "predicted_negative": true_negative + false_negative,
        "count": len(labels),
    }


def positive_prevalence(y_true: Iterable[Any]) -> float:
    """Return the positive-class (late) prevalence baseline over labels."""
    labels = validate_labels(y_true)
    return float(np.mean(labels))


# Explicit alias for reports that call this the prevalence baseline.
positive_prevalence_baseline = positive_prevalence


def evaluate_binary_metrics(
    y_true: Iterable[Any],
    y_prob: Iterable[Any],
    *,
    threshold: float,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute all P4.1b binary metrics in one JSON-serializable dictionary.

    The threshold must be supplied explicitly (typically chosen on validation
    data only, never tuned on the test set). Undefined discrimination metrics
    are emitted as ``{"value": null, "reason": "..."}`` rather than zero.
    """
    labels, probabilities = _validated_inputs(y_true, y_prob)
    threshold_value = _validate_threshold(threshold)
    validated_bins = _validate_n_bins(n_bins)
    return {
        "positive_class": "isLate=true",
        "count": int(len(labels)),
        "positive_count": int(np.sum(labels)),
        "positive_prevalence": float(np.mean(labels)),
        "threshold": threshold_value,
        "average_precision": _average_precision_validated(
            labels, probabilities
        ).to_dict(),
        "roc_auc": _roc_auc_validated(labels, probabilities).to_dict(),
        "brier_score": _brier_score_validated(labels, probabilities).to_dict(),
        "calibration_curve": _calibration_curve_validated(
            labels, probabilities, n_bins=validated_bins
        ),
        "confusion_matrix": confusion_matrix_at_threshold(
            labels, probabilities, threshold=threshold_value
        ),
    }


__all__ = [
    "MetricResult",
    "average_precision",
    "brier_score",
    "calibration_curve",
    "confusion_matrix_at_threshold",
    "evaluate_binary_metrics",
    "positive_prevalence",
    "positive_prevalence_baseline",
    "roc_auc",
    "validate_labels",
    "validate_probabilities",
]
