"""Training orchestrator tests for P4.1c.

Every dataset in this file is explicitly synthetic and constructed only to
exercise guardrails, temporal splitting, preprocessing isolation, model
selection, provenance and failure behavior. No synthetic result is intended as
evidence of DealBridge model quality.
"""

from __future__ import annotations

import copy
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from dealbridge_ml import models as model_module  # noqa: E402
from dealbridge_ml import train  # noqa: E402
from dealbridge_ml.dataset import DatasetValidationError  # noqa: E402
from dealbridge_ml.preprocess import (  # noqa: E402
    CANONICAL_FEATURE_ORDER,
    OUTPUT_FEATURE_NAMES,
    deserialize_preprocessing_spec,
)
from dealbridge_ml.schema import (  # noqa: E402
    CATEGORY_VALUES,
    level_for_score,
)
from dealbridge_ml.splits import SplitError  # noqa: E402

TRAIN_CUTOFF = "2026-03-31"
VALIDATION_CUTOFF = "2026-06-30"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "valid_synthetic_dataset.jsonl"


def rid(number: int) -> str:
    return f"{number:016x}"


def make_record(
    number: int,
    created_at: date,
    promised_due: date,
    actual_completion: date,
    *,
    category: str,
    score: int,
    title_length: int | None = None,
    description_length: int | None = None,
) -> dict:
    """Construct one schema-valid synthetic training row."""
    index = number
    delay = max(0, (actual_completion - promised_due).days)
    is_late = delay > 0
    has_acceptance = index % 3 != 0
    obligation_count = index % 5
    title = 10 + (index % 9) if title_length is None else title_length
    description = 20 + ((index * 7) % 31) if description_length is None else description_length
    return {
        "schemaVersion": "dealbridge-training-dataset-v1",
        "recordId": rid(number),
        "createdAtDate": created_at.isoformat(),
        "promisedDueDate": promised_due.isoformat(),
        "validation": {
            "actualCompletionDate": actual_completion.isoformat(),
            "delayDurationDays": delay,
            "outcome": "delayed" if is_late else "fulfilled",
        },
        "features": {
            "leadTimeDays": (promised_due - created_at).days,
            "dueWeekday": (promised_due.weekday() + 1) % 7,
            "dueDayOfMonth": promised_due.day,
            "dueIsMonthEnd": (promised_due + timedelta(days=1)).month != promised_due.month,
            "category": category,
            "titleLength": title,
            "descriptionLength": description,
            "descriptionWordCount": 3 + (index % 8),
            "hasAcceptanceCriteria": has_acceptance,
            "acceptanceCriteriaLength": (5 + index % 6) if has_acceptance else 0,
            "obligationCount": obligation_count,
            "obligationTotalLength": obligation_count * (6 + index % 4),
            "phase1ScoreAtCreation": score,
            "phase1LevelAtCreation": level_for_score(score),
            "phase1FactorCountAtCreation": index % 5,
        },
        "label": {"isLate": is_late},
    }


def make_synthetic_records() -> list[dict]:
    """Generate a deterministic synthetic dataset with evaluable partitions."""
    records: list[dict] = []
    number = 1

    # 30 training rows, all outcomes completed by 2026-03-31.
    for i in range(30):
        created = date(2026, 1, 1) + timedelta(days=i % 45)
        promised = created + timedelta(days=7 + (i % 10))
        late = i % 2 == 0
        actual = promised + timedelta(days=(2 + i % 3) if late else 0)
        records.append(
            make_record(
                number,
                created,
                promised,
                actual,
                category=CATEGORY_VALUES[i % len(CATEGORY_VALUES)],
                score=(i * 13) % 101,
            )
        )
        number += 1

    # 12 validation rows created in the validation window and completed by cutoff.
    for i in range(12):
        created = date(2026, 4, 1) + timedelta(days=i * 4)
        promised = created + timedelta(days=6 + (i % 7))
        late = i % 2 == 1
        actual = promised + timedelta(days=3 if late else 0)
        records.append(
            make_record(
                number,
                created,
                promised,
                actual,
                category=CATEGORY_VALUES[(i + 2) % len(CATEGORY_VALUES)],
                score=(i * 17) % 101,
            )
        )
        number += 1

    # 17 test rows created strictly after validation_cutoff.
    for i in range(17):
        created = date(2026, 7, 1) + timedelta(days=i * 3)
        promised = created + timedelta(days=5 + (i % 6))
        late = i % 2 == 0
        actual = promised + timedelta(days=4 if late else 0)
        records.append(
            make_record(
                number,
                created,
                promised,
                actual,
                category=CATEGORY_VALUES[(i + 4) % len(CATEGORY_VALUES)],
                score=(i * 19) % 101,
            )
        )
        number += 1

    return records


def write_dataset(tmp_path: Path, records: list[dict], name: str = "synthetic.jsonl") -> Path:
    path = tmp_path / name
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in records) + "\n",
        encoding="utf-8",
    )
    return path


def run_records(
    tmp_path: Path,
    records: list[dict],
    *,
    run_id: str = "test-run",
    name: str = "synthetic.jsonl",
    allow_below_advisory_threshold: bool = True,
    **kwargs,
):
    path = write_dataset(tmp_path, records, name=name)
    return train.run_training(
        path,
        training_cutoff=TRAIN_CUTOFF,
        validation_cutoff=VALIDATION_CUTOFF,
        allow_below_advisory_threshold=allow_below_advisory_threshold,
        runs_dir=tmp_path / "runs",
        run_id=run_id,
        **kwargs,
    )


def test_guardrails_accept_dataset_above_thresholds_without_override():
    gate = train.check_dataset_guardrails(
        make_synthetic_records(),
        minimum_records=10,
        minimum_late_records=5,
    )
    assert gate.below_minimum_records is False
    assert gate.below_minimum_late_records is False
    assert gate.override_requested is False
    assert gate.override_applied is False
    assert gate.warnings == ()


def test_default_guardrails_refuse_current_fixture_before_any_fitting(monkeypatch, tmp_path):
    calls = {"fit": 0, "split": 0, "build": 0}

    def forbidden_fit(*args, **kwargs):
        calls["fit"] += 1
        raise AssertionError("preprocessing must not fit before guardrail approval")

    def forbidden_split(*args, **kwargs):
        calls["split"] += 1
        raise AssertionError("splitting must not occur before guardrail approval")

    def forbidden_build(*args, **kwargs):
        calls["build"] += 1
        raise AssertionError("models must not be built before guardrail approval")

    monkeypatch.setattr(train, "fit_preprocessing_spec", forbidden_fit)
    monkeypatch.setattr(train, "split_temporal", forbidden_split)
    monkeypatch.setattr(model_module, "build_model", forbidden_build)

    with pytest.raises(train.GuardrailError, match="refusing to train before fitting"):
        train.run_training(
            FIXTURE,
            training_cutoff=TRAIN_CUTOFF,
            validation_cutoff=VALIDATION_CUTOFF,
            runs_dir=tmp_path / "runs",
            run_id="refused",
        )

    assert calls == {"fit": 0, "split": 0, "build": 0}
    assert not (tmp_path / "runs").exists()


def test_explicit_override_is_logged_warns_and_saves_all_artifacts(tmp_path, capsys):
    records = make_synthetic_records()
    result = run_records(tmp_path, records, run_id="override-run")
    captured = capsys.readouterr()
    assert "WARNING" in captured.err
    assert "--allow-below-advisory-threshold" in captured.err
    assert "not statistical guarantees" in captured.err

    manifest = result.manifest
    assert manifest["guardrails"]["record_count"] == len(records)
    assert manifest["guardrails"]["late_count"] == sum(
        1 for row in records if row["label"]["isLate"]
    )
    assert manifest["guardrails"]["override_requested"] is True
    assert manifest["guardrails"]["override_applied"] is True
    assert manifest["guardrails"]["warnings"]
    override = manifest["advisory_threshold_override"]
    assert override["flag"] == "--allow-below-advisory-threshold"
    assert override["requested"] is True
    assert override["applied"] is True
    assert override["warnings"] == manifest["guardrails"]["warnings"]

    run_dir = result.run_dir
    assert run_dir.parent == tmp_path / "runs"
    required = {
        "run_manifest.json",
        "validation_metrics.json",
        "test_metrics.json",
        "preprocessing_spec.json",
    }
    present = {path.name for path in run_dir.iterdir()}
    assert required <= present

    manifest_on_disk = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    validation_on_disk = json.loads(
        (run_dir / "validation_metrics.json").read_text(encoding="utf-8")
    )
    test_on_disk = json.loads((run_dir / "test_metrics.json").read_text(encoding="utf-8"))
    assert manifest_on_disk == manifest
    assert validation_on_disk == manifest["validation_metrics"]
    assert test_on_disk == manifest["test_metrics"]

    spec_on_disk = deserialize_preprocessing_spec(
        (run_dir / "preprocessing_spec.json").read_text(encoding="utf-8")
    )
    assert spec_on_disk.to_dict() == manifest["preprocessing_spec"]

    for name in model_module.MODEL_ORDER:
        status = manifest["model_status"][name]
        if status["status"] == "eligible":
            artifact = run_dir / manifest["artifacts"]["models"][name]
            assert artifact.is_file()
        else:
            assert status["reason"]
            assert name not in manifest["artifacts"]["models"]

    assert manifest["artifacts"]["models"][result.selected_model] == (
        manifest["artifacts"]["selected_model_artifact"]
    )
    assert (run_dir / manifest["artifacts"]["selected_model_artifact"]).is_file()


def test_override_never_bypasses_schema_or_temporal_split_validation(monkeypatch, tmp_path):
    calls = {"fit": 0}

    def forbidden_fit(*args, **kwargs):
        calls["fit"] += 1
        raise AssertionError("preprocessing must not fit when validation fails")

    monkeypatch.setattr(train, "fit_preprocessing_spec", forbidden_fit)

    invalid_records = make_synthetic_records()
    invalid_records[0]["features"]["titleLength"] = -1
    with pytest.raises(DatasetValidationError, match="titleLength"):
        run_records(tmp_path, invalid_records, run_id="invalid-row")

    records = make_synthetic_records()
    single_class_test = [
        row
        for row in records
        if not (
            row["createdAtDate"] > VALIDATION_CUTOFF and row["label"]["isLate"]
        )
    ]
    with pytest.raises(SplitError, match="test partition contains only one class"):
        run_records(tmp_path, single_class_test, run_id="single-class")

    no_test = [row for row in records if row["createdAtDate"] <= VALIDATION_CUTOFF]
    with pytest.raises(SplitError, match="test partition is empty"):
        run_records(tmp_path, no_test, run_id="empty-test")

    assert calls["fit"] == 0
    assert not (tmp_path / "runs").exists()


def test_preprocessing_is_fit_only_on_training_rows(monkeypatch, tmp_path):
    base = make_synthetic_records()
    modified = copy.deepcopy(base)
    for row in modified:
        if row["createdAtDate"] > TRAIN_CUTOFF:
            # Change only validation/test feature values; training rows stay identical.
            row["features"]["titleLength"] += 777
            row["features"]["descriptionLength"] += 555

    captured = {"calls": 0, "row_counts": []}
    original_fit = train.fit_preprocessing_spec

    def spy_fit(rows, *, scale_numeric=True):
        row_list = list(rows)
        captured["calls"] += 1
        captured["row_counts"].append(len(row_list))
        return original_fit(row_list, scale_numeric=scale_numeric)

    monkeypatch.setattr(train, "fit_preprocessing_spec", spy_fit)
    first = run_records(tmp_path, base, run_id="fit-a", name="a.jsonl")
    second = run_records(tmp_path, modified, run_id="fit-b", name="b.jsonl")

    assert captured["calls"] == 2
    assert captured["row_counts"] == [
        first.manifest["row_counts"]["train"],
        second.manifest["row_counts"]["train"],
    ]
    assert first.manifest["row_counts"]["train"] == 30
    # Changing validation/test features must not change fitted scaler parameters.
    assert first.manifest["preprocessing_spec"] == second.manifest["preprocessing_spec"]


def test_validation_threshold_selection_is_deterministic_and_validation_only():
    info = train.select_threshold_from_validation(
        [0, 1, 1, 0],
        [0.1, 0.9, 0.8, 0.2],
    )
    assert info["threshold"] == pytest.approx(0.8)
    assert info["validation_f1"] == pytest.approx(1.0)
    assert "validation" in info["criterion"]
    with pytest.raises(train.TrainingError, match="equal length"):
        train.select_threshold_from_validation([0, 1], [0.5])
    with pytest.raises(train.TrainingError, match="empty"):
        train.select_threshold_from_validation([], [])


def test_selection_uses_validation_only_and_test_evaluated_exactly_once(
    tmp_path, monkeypatch
):
    records = make_synthetic_records()
    calls: list[tuple[int, float]] = []
    original_eval = train.evaluate_binary_metrics

    def spy_eval(y_true, y_prob, *, threshold, n_bins=10):
        calls.append((len(list(y_true)), float(threshold)))
        return original_eval(y_true, y_prob, threshold=threshold, n_bins=n_bins)

    monkeypatch.setattr(train, "evaluate_binary_metrics", spy_eval)
    result = run_records(tmp_path, records, run_id="selection")
    manifest = result.manifest

    selected = manifest["selected_model"]
    validation_models = manifest["validation_metrics"]["models"]
    eligible_ap = {
        name: entry["metrics"]["average_precision"]["value"]
        for name, entry in validation_models.items()
        if entry["status"] == "eligible"
    }
    assert selected in eligible_ap
    assert selected == max(eligible_ap, key=lambda name: eligible_ap[name])
    assert manifest["model_selection"]["selected_model"] == selected
    assert manifest["model_selection"]["used_test_data"] is False
    assert manifest["test_metrics"]["selected_model"] == selected
    assert manifest["test_metrics"]["evaluated_once"] is True
    assert "never used" in manifest["test_metrics"]["evaluation_policy"]
    assert "not tuned on test data" in manifest["test_metrics"]["threshold_source"]
    assert manifest["test_metrics"]["threshold"] == pytest.approx(
        manifest["model_selection"]["selected_validation_threshold"]
    )
    assert manifest["test_metrics"]["threshold"] == pytest.approx(
        validation_models[selected]["threshold"]
    )

    test_row_count = manifest["row_counts"]["test"]
    validation_row_count = manifest["row_counts"]["validation"]
    assert test_row_count == 17
    assert validation_row_count == 12
    assert test_row_count != validation_row_count
    test_calls = [call for call in calls if call[0] == test_row_count]
    assert len(test_calls) == 1
    assert test_calls[0][1] == pytest.approx(manifest["test_metrics"]["threshold"])
    validation_calls = [call for call in calls if call[0] == validation_row_count]
    assert len(validation_calls) == len(eligible_ap)


class _MarkerModel:
    """Synthetic fake estimator used only to test selection isolation."""

    def __init__(self, aligned: bool):
        self.aligned = aligned
        self.classes_ = None

    def fit(self, features, labels):
        self.classes_ = np.asarray([0, 1])
        return self

    def predict_proba(self, features):
        marker = np.clip(np.asarray(features[:, 12], dtype=np.float64), 0.0, 1.0)
        positive = marker if self.aligned else 1.0 - marker
        return np.column_stack([1.0 - positive, positive])


def test_model_is_selected_by_validation_not_test_performance(tmp_path, monkeypatch):
    records = make_synthetic_records()
    for row in records:
        created = row["createdAtDate"]
        if created > VALIDATION_CUTOFF:
            # Test marker is inverted relative to the label, so the flipped fake
            # model would look perfect on test but poor on validation.
            row["features"]["titleLength"] = 0 if row["label"]["isLate"] else 1000
        elif created > TRAIN_CUTOFF:
            row["features"]["titleLength"] = 1000 if row["label"]["isLate"] else 0
        else:
            row["features"]["titleLength"] = 500

    original_build = model_module.build_model

    def fake_build(name, *, seed=42):
        if name == "logistic_regression":
            return _MarkerModel(aligned=True)
        if name == "random_forest":
            return _MarkerModel(aligned=False)
        return original_build(name, seed=seed)

    monkeypatch.setattr(model_module, "build_model", fake_build)
    result = run_records(
        tmp_path,
        records,
        run_id="validation-not-test",
        scale_numeric=False,
    )
    manifest = result.manifest
    assert manifest["selected_model"] == "logistic_regression"
    validation_models = manifest["validation_metrics"]["models"]
    aligned_ap = validation_models["logistic_regression"]["metrics"][
        "average_precision"
    ]["value"]
    flipped_ap = validation_models["random_forest"]["metrics"][
        "average_precision"
    ]["value"]
    assert aligned_ap > flipped_ap
    # The selected (validation-best) model does not look perfect on test.
    assert manifest["test_metrics"]["metrics"]["average_precision"]["value"] < 1.0


def test_model_with_invalid_outputs_is_marked_ineligible_not_scored_zero(
    tmp_path, monkeypatch
):
    original_build = model_module.build_model

    class _BadModel:
        def fit(self, features, labels):
            self.classes_ = np.asarray([0, 1])
            return self

        def predict_proba(self, features):
            return np.full((len(features), 2), np.nan)

    def fake_build(name, *, seed=42):
        if name == "random_forest":
            return _BadModel()
        return original_build(name, seed=seed)

    monkeypatch.setattr(model_module, "build_model", fake_build)
    result = run_records(tmp_path, make_synthetic_records(), run_id="ineligible")
    manifest = result.manifest
    random_forest = manifest["validation_metrics"]["models"]["random_forest"]
    assert random_forest["status"] == "ineligible"
    assert "ModelOutputError" in random_forest["reason"]
    assert "non-finite" in random_forest["reason"]
    assert random_forest["metrics"] is None
    assert all(
        candidate["model"] != "random_forest"
        for candidate in manifest["model_selection"]["candidates"]
    )
    assert result.selected_model != "random_forest"


def test_no_eligible_models_raises_before_saving_artifacts(tmp_path, monkeypatch):
    def unavailable(*args, **kwargs):
        raise model_module.MissingDependencyError("dependency unavailable in test")

    monkeypatch.setattr(model_module, "build_model", unavailable)
    with pytest.raises(train.TrainingError, match="no eligible models"):
        run_records(tmp_path, make_synthetic_records(), run_id="none-eligible")
    assert not (tmp_path / "runs").exists()


def test_manifest_records_complete_provenance(tmp_path):
    records = make_synthetic_records()
    path = write_dataset(tmp_path, records, name="provenance.jsonl")
    result = train.run_training(
        path,
        training_cutoff=TRAIN_CUTOFF,
        validation_cutoff=VALIDATION_CUTOFF,
        allow_below_advisory_threshold=True,
        random_seed=123,
        runs_dir=tmp_path / "runs",
        run_id="provenance-run",
    )
    manifest = result.manifest
    expected_sha = hashlib.sha256(path.read_bytes()).hexdigest()

    assert manifest["dataset_sha256"] == expected_sha
    assert manifest["schema_version"] == "dealbridge-training-dataset-v1"
    assert manifest["git_commit_sha"] is None or (
        len(manifest["git_commit_sha"]) == 40
    )
    assert manifest["feature_order"] == list(CANONICAL_FEATURE_ORDER)
    assert len(manifest["feature_order"]) == 15
    assert manifest["output_feature_order"] == list(OUTPUT_FEATURE_NAMES)
    assert len(manifest["output_feature_order"]) == 22
    assert manifest["output_feature_dimension"] == 22
    assert manifest["preprocessing_spec_version"] == "dealbridge-preprocessing-v1"
    assert manifest["preprocessing_spec"]["scale_numeric"] is True
    assert len(manifest["preprocessing_spec"]["numeric_means"]) == 11
    assert len(manifest["preprocessing_spec"]["numeric_stds"]) == 11

    assert manifest["python_version"]
    for dependency in ("numpy", "scipy", "scikit-learn", "joblib"):
        assert manifest["dependencies"][dependency]
    assert "xgboost" in manifest["dependencies"]
    assert manifest["random_seed"] == 123
    assert manifest["temporal_cutoffs"] == {
        "training_cutoff": TRAIN_CUTOFF,
        "validation_cutoff": VALIDATION_CUTOFF,
    }
    assert set(manifest["model_hyperparameters"]) == set(model_module.MODEL_ORDER)
    for name in model_module.MODEL_ORDER:
        assert manifest["model_hyperparameters"][name]["random_state"] == 123
        if name != "logistic_regression":
            assert manifest["model_hyperparameters"][name]["n_jobs"] == 1
        assert manifest["model_configurations"][name]["thread_configuration"]

    assert manifest["row_counts"]["train"] == 30
    assert manifest["row_counts"]["validation"] == 12
    assert manifest["row_counts"]["test"] == 17
    for partition in ("train", "validation", "test", "excluded_unavailable"):
        distribution = manifest["class_distributions"][partition]
        assert set(distribution) == {
            "count",
            "late_count",
            "on_time_count",
            "late_prevalence",
        }
    assert manifest["guardrails"]["override_requested"] is True
    assert manifest["guardrails"]["override_applied"] is True
    assert manifest["validation_metrics"]["models"]
    assert manifest["test_metrics"]["metrics"]
    limitations = " ".join(manifest["known_limitations"]).lower()
    assert "not a leakage-proof reconstruction" in limitations
    assert "not statistical guarantees" in limitations
    assert "not claimed to be production-quality" in limitations

    serialized_manifest = json.dumps(manifest, sort_keys=True)
    # Raw record identifiers from the dataset are not copied into provenance.
    for row in records:
        assert row["recordId"] not in serialized_manifest


def test_cli_refuses_without_override_and_succeeds_with_explicit_override(
    tmp_path, capsys
):
    path = write_dataset(tmp_path, make_synthetic_records(), name="cli.jsonl")
    runs = tmp_path / "runs"
    base_args = [
        "--dataset",
        str(path),
        "--training-cutoff",
        TRAIN_CUTOFF,
        "--validation-cutoff",
        VALIDATION_CUTOFF,
        "--runs-dir",
        str(runs),
    ]

    refused_code = train.main(base_args + ["--run-id", "cli-refused"])
    refused = capsys.readouterr()
    assert refused_code == 2
    assert "refusing to train before fitting" in refused.err
    assert not (runs / "cli-refused").exists()

    ok_code = train.main(
        base_args
        + ["--allow-below-advisory-threshold", "--run-id", "cli-ok"]
    )
    succeeded = capsys.readouterr()
    assert ok_code == 0
    assert "WARNING" in succeeded.err
    assert "--allow-below-advisory-threshold" in succeeded.err
    summary = json.loads(succeeded.out)
    assert summary["run_id"] == "cli-ok"
    assert summary["selected_model"] in model_module.MODEL_ORDER
    assert summary["test_evaluated_once"] is True
    assert (runs / "cli-ok" / "run_manifest.json").is_file()
