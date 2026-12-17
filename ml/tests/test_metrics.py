"""Metric tests for P4.1b.

All label/probability arrays below are tiny hand-constructed synthetic values
for checking arithmetic and edge behavior only. They are not DealBridge model
predictions and must not be read as model performance evidence.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import pytest

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from dealbridge_ml.metrics import (  # noqa: E402
    MetricResult,
    average_precision,
    brier_score,
    calibration_curve,
    confusion_matrix_at_threshold,
    evaluate_binary_metrics,
    positive_prevalence,
    positive_prevalence_baseline,
    roc_auc,
    validate_labels,
    validate_probabilities,
)


def test_perfect_separating_predictions_have_known_metric_values():
    y = [0, 0, 1, 1]
    p = [0.1, 0.2, 0.8, 0.9]

    ap = average_precision(y, p)
    assert isinstance(ap, MetricResult)
    assert ap.value == pytest.approx(1.0)
    assert ap.reason is None
    assert ap.to_dict()["value"] == pytest.approx(1.0)
    assert ap.to_dict()["reason"] is None

    auc = roc_auc(y, p)
    assert auc.value == pytest.approx(1.0)
    assert auc.reason is None

    brier = brier_score(y, p)
    assert brier.value == pytest.approx(0.025)
    assert brier.reason is None

    # Boolean labels are accepted as the same binary labels.
    assert average_precision([False, False, True, True], p).value == pytest.approx(1.0)
    assert roc_auc([False, False, True, True], p).value == pytest.approx(1.0)


def test_imperfect_predictions_are_never_reported_as_more_than_perfect():
    y = [0, 1, 0, 1]
    p = [0.4, 0.7, 0.6, 0.2]
    ap = average_precision(y, p)
    auc = roc_auc(y, p)
    brier = brier_score(y, p)
    assert ap.value is not None and 0.0 <= ap.value <= 1.0
    assert auc.value is not None and 0.0 <= auc.value <= 1.0
    assert brier.value is not None and 0.0 <= brier.value <= 1.0


def test_positive_prevalence_baseline():
    assert positive_prevalence([False, True, True, False]) == pytest.approx(0.5)
    assert positive_prevalence([0, 0, 0]) == pytest.approx(0.0)
    assert positive_prevalence([1, 1]) == pytest.approx(1.0)
    assert positive_prevalence_baseline([True, False, False]) == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    ("y", "p", "expected_brier"),
    [
        ([0, 0, 0], [0.1, 0.2, 0.3], 0.14 / 3),
        ([1, 1, 1], [0.2, 0.2, 0.2], 0.64),
    ],
)
def test_single_class_split_returns_null_with_reason_for_undefined_metrics(
    y, p, expected_brier
):
    ap = average_precision(y, p)
    assert ap.value is None
    assert ap.reason is not None and "single class" in ap.reason

    auc = roc_auc(y, p)
    assert auc.value is None
    assert auc.reason is not None and "single class" in auc.reason

    # Brier score, confusion matrix, prevalence and calibration bins are still
    # mathematically defined for a single-class label vector.
    brier = brier_score(y, p)
    assert brier.value == pytest.approx(expected_brier)
    assert brier.reason is None

    assert positive_prevalence(y) == pytest.approx(sum(y) / len(y))

    matrix = confusion_matrix_at_threshold(y, p, threshold=0.5)
    assert matrix["count"] == len(y)
    assert matrix["true_negative"] + matrix["false_positive"] == len(y) - sum(y)
    assert matrix["false_negative"] + matrix["true_positive"] == sum(y)

    curve = calibration_curve(y, p, n_bins=5)
    assert isinstance(curve, list)
    assert sum(point["count"] for point in curve) == len(y)

    summary = evaluate_binary_metrics(y, p, threshold=0.5, n_bins=5)
    assert summary["average_precision"]["value"] is None
    assert "single class" in summary["average_precision"]["reason"]
    assert summary["roc_auc"]["value"] is None
    assert "single class" in summary["roc_auc"]["reason"]
    assert summary["brier_score"]["value"] == pytest.approx(expected_brier)
    assert summary["brier_score"]["reason"] is None


def test_calibration_curve_uniform_bins_counts_and_empty_bin_omission():
    y = [0, 0, 1, 1]
    p = [0.1, 0.2, 0.8, 0.9]
    curve = calibration_curve(y, p, n_bins=2)
    assert curve == [
        {
            "bin_index": 0,
            "bin_lower": 0.0,
            "bin_upper": 0.5,
            "count": 2,
            "mean_predicted": pytest.approx(0.15),
            "fraction_positive": 0.0,
        },
        {
            "bin_index": 1,
            "bin_lower": 0.5,
            "bin_upper": 1.0,
            "count": 2,
            "mean_predicted": pytest.approx(0.85),
            "fraction_positive": 1.0,
        },
    ]

    # 0.5 belongs to the upper bin; 1.0 belongs to the final bin.
    boundary = calibration_curve([0, 0, 0], [0.0, 0.5, 1.0], n_bins=2)
    assert boundary[0]["bin_index"] == 0
    assert boundary[0]["count"] == 1
    assert boundary[0]["mean_predicted"] == pytest.approx(0.0)
    assert boundary[1]["bin_index"] == 1
    assert boundary[1]["count"] == 2
    assert boundary[1]["mean_predicted"] == pytest.approx(0.75)

    sparse = calibration_curve([0, 1], [0.1, 0.9], n_bins=5)
    assert [point["bin_index"] for point in sparse] == [0, 4]
    assert [point["count"] for point in sparse] == [1, 1]


def test_confusion_matrix_uses_explicit_threshold_with_greater_or_equal_rule():
    y = [0, 0, 1, 1]
    p = [0.1, 0.6, 0.4, 0.9]
    matrix = confusion_matrix_at_threshold(y, p, threshold=0.5)
    assert matrix == {
        "threshold": 0.5,
        "prediction_rule": "probability >= threshold",
        "true_negative": 1,
        "false_positive": 1,
        "false_negative": 1,
        "true_positive": 1,
        "predicted_positive": 2,
        "predicted_negative": 2,
        "count": 4,
    }

    # Exactly equal to the threshold is predicted positive.
    assert confusion_matrix_at_threshold([1], [0.5], threshold=0.5)["true_positive"] == 1
    assert confusion_matrix_at_threshold([1], [0.5], threshold=0.5001)["false_negative"] == 1
    assert confusion_matrix_at_threshold([0], [0.5], threshold=0.5)["false_positive"] == 1
    assert confusion_matrix_at_threshold([0], [0.0], threshold=0.0)["false_positive"] == 1


def test_metric_input_validation_for_lengths_and_ranges():
    with pytest.raises(ValueError, match="equal length"):
        average_precision([0, 1], [0.5])
    with pytest.raises(ValueError, match="equal length"):
        roc_auc([0, 1], [0.5, 0.6, 0.7])
    with pytest.raises(ValueError, match="equal length"):
        brier_score([0, 1], [0.5])
    with pytest.raises(ValueError, match="equal length"):
        calibration_curve([0, 1], [0.5])
    with pytest.raises(ValueError, match="equal length"):
        confusion_matrix_at_threshold([0, 1], [0.5], threshold=0.5)

    for bad_probability in (-0.01, 1.01, float("nan"), float("inf"), float("-inf"), True, "0.5", None):
        with pytest.raises(ValueError):
            average_precision([0, 1], [0.5, bad_probability])

    for bad_label in ([0, 2], [0, -1], [0, 0.5], [0, "1"], [0, None], [0, [1]]):
        with pytest.raises(ValueError):
            average_precision(bad_label, [0.5, 0.5])

    with pytest.raises(ValueError, match="empty"):
        validate_labels([])
    with pytest.raises(ValueError, match="sequence"):
        validate_labels(None)
    with pytest.raises(ValueError, match="sequence"):
        validate_labels("01")
    with pytest.raises(ValueError, match="sequence"):
        validate_probabilities(None, 2)

    assert validate_labels([True, 0, 1, False]).tolist() == [1, 0, 1, 0]
    assert validate_probabilities([0, 0.5, 1], 3).tolist() == [0.0, 0.5, 1.0]


def test_threshold_and_calibration_bin_validation():
    for bad_threshold in (-0.01, 1.01, math.nan, math.inf, True, False, "0.5", None):
        with pytest.raises(ValueError, match="threshold"):
            confusion_matrix_at_threshold([0, 1], [0.4, 0.6], threshold=bad_threshold)
        with pytest.raises(ValueError, match="threshold"):
            evaluate_binary_metrics([0, 1], [0.4, 0.6], threshold=bad_threshold)

    with pytest.raises(TypeError):
        confusion_matrix_at_threshold([0, 1], [0.4, 0.6])  # threshold is required

    for bad_bins in (0, -1, 1.5, True, "5", None):
        with pytest.raises(ValueError, match="n_bins"):
            calibration_curve([0, 1], [0.4, 0.6], n_bins=bad_bins)


def test_evaluate_binary_metrics_is_json_serializable_and_combines_outputs():
    y = [0, 0, 1, 1]
    p = [0.1, 0.2, 0.8, 0.9]
    summary = evaluate_binary_metrics(y, p, threshold=0.5, n_bins=2)
    assert summary["positive_class"] == "isLate=true"
    assert summary["count"] == 4
    assert summary["positive_count"] == 2
    assert summary["positive_prevalence"] == pytest.approx(0.5)
    assert summary["threshold"] == 0.5
    assert summary["average_precision"]["value"] == pytest.approx(1.0)
    assert summary["roc_auc"]["value"] == pytest.approx(1.0)
    assert summary["brier_score"]["value"] == pytest.approx(0.025)
    assert len(summary["calibration_curve"]) == 2
    assert summary["confusion_matrix"]["true_positive"] == 2
    assert summary["confusion_matrix"]["true_negative"] == 2
    assert summary["confusion_matrix"]["false_positive"] == 0
    assert summary["confusion_matrix"]["false_negative"] == 0
    assert json.loads(json.dumps(summary)) == summary
