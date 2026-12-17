"""Command-line training orchestrator for the offline DealBridge pipeline.

This is build-time / offline tooling only. It never modifies Forge source,
manifest files, Phase 3 artifacts or the production rule engine, and it does not
implement ONNX export.

The orchestration order is intentionally strict and auditable:

1. Load and strictly validate the JSONL dataset.
2. Compute dataset SHA-256 and run provenance.
3. Enforce advisory dataset-size guardrails (before any fitting).
4. Create deterministic temporal train/validation/test splits.
5. Fit preprocessing on training rows only.
6. Transform validation and test rows with the frozen training spec.
7. Train each configured model family.
8. Evaluate validation metrics and select the model with the highest
   validation Average Precision.
9. Evaluate the selected model on the test partition exactly once.

Test labels are not read until the final evaluation step, and test outcomes are
never used for preprocessing fitting, model selection, calibration or threshold
selection.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
from typing import Any, Sequence

import joblib
import numpy as np

from . import models as model_module
from .dataset import (
    DatasetValidationError,
    dataset_sha256,
    load_dataset,
    validate_dataset_rows,
)
from .metrics import evaluate_binary_metrics
from .preprocess import (
    CANONICAL_FEATURE_ORDER,
    EXPECTED_OUTPUT_DIMENSION,
    OUTPUT_FEATURE_NAMES,
    PREPROCESSING_SPEC_VERSION,
    PreprocessingError,
    fit_preprocessing_spec,
    serialize_preprocessing_spec,
    transform_feature_rows,
)
from .schema import DATASET_SCHEMA_VERSION
from .splits import LIMITATIONS as SPLIT_LIMITATIONS
from .splits import SplitError, split_temporal

ML_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ML_ROOT.parent
DEFAULT_RUNS_DIR = ML_ROOT / "runs"

PIPELINE_VERSION = "dealbridge-p4.1c"

# Conservative initial engineering gates. These are not statistical guarantees.
DEFAULT_MIN_RECORDS = 200
DEFAULT_MIN_LATE_RECORDS = 50
OVERRIDE_FLAG = "--allow-below-advisory-threshold"

TRAINING_LIMITATIONS = (
    "Advisory dataset-size thresholds (200 labelled rows and 50 late positives) "
    "are conservative engineering gates, not statistical guarantees of model quality.",
    "No hyperparameter search or probability calibration is performed; the three "
    "models use fixed conservative initial settings and are not claimed to be "
    "production-quality models.",
    "Validation outcomes are used only for model selection and validation-time "
    "threshold choice; test outcomes are reserved for one retrospective final "
    "evaluation and are never used for preprocessing fitting, model selection, "
    "calibration or threshold tuning.",
    "Small synthetic unit-test datasets are only for exercising infrastructure and "
    "must never be presented as operational evidence of model performance.",
    "Synthetic or below-threshold operational datasets do not establish real-world "
    "predictive performance.",
)


class TrainingError(ValueError):
    """Base class for orchestration failures."""


class GuardrailError(TrainingError):
    """Raised when advisory dataset-size guardrails refuse training."""


@dataclass(frozen=True)
class GuardrailResult:
    """Audit record of the advisory dataset-size guardrail decision."""

    record_count: int
    late_count: int
    on_time_count: int
    minimum_records: int
    minimum_late_records: int
    below_minimum_records: bool
    below_minimum_late_records: bool
    override_requested: bool
    override_applied: bool
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_count": self.record_count,
            "late_count": self.late_count,
            "on_time_count": self.on_time_count,
            "minimum_records": self.minimum_records,
            "minimum_late_records": self.minimum_late_records,
            "below_minimum_records": self.below_minimum_records,
            "below_minimum_late_records": self.below_minimum_late_records,
            "override_requested": self.override_requested,
            "override_flag": OVERRIDE_FLAG,
            "override_applied": self.override_applied,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class TrainingResult:
    """Result returned by :func:`run_training` after artifacts are saved."""

    run_id: str
    run_dir: Path
    manifest: dict[str, Any]
    selected_model: str

    @property
    def manifest_path(self) -> Path:
        return self.run_dir / "run_manifest.json"


def _validate_positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise TrainingError(f"{name} must be a positive integer.")
    return value


def check_dataset_guardrails(
    records: Sequence[dict[str, Any]],
    *,
    minimum_records: int = DEFAULT_MIN_RECORDS,
    minimum_late_records: int = DEFAULT_MIN_LATE_RECORDS,
    allow_below_advisory_threshold: bool = False,
) -> GuardrailResult:
    """Enforce advisory dataset-size guardrails before any fitting.

    The defaults are 200 labelled records and 50 positive (late) records. The
    explicit override permits a below-threshold engineering run only while
    recording the flag and prominent warnings in the manifest; it never bypasses
    schema validation or temporal split validation.
    """
    min_records = _validate_positive_int(minimum_records, "minimum_records")
    min_late = _validate_positive_int(minimum_late_records, "minimum_late_records")
    if type(allow_below_advisory_threshold) is not bool:
        raise TrainingError("allow_below_advisory_threshold must be a boolean.")

    try:
        validated = validate_dataset_rows(records)
    except DatasetValidationError as error:
        raise GuardrailError(f"cannot evaluate guardrails: {error}") from error

    record_count = len(validated)
    late_count = sum(1 for row in validated if row["label"]["isLate"] is True)
    on_time_count = record_count - late_count
    below_records = record_count < min_records
    below_late = late_count < min_late
    below_any = below_records or below_late

    warnings: list[str] = []
    if allow_below_advisory_threshold:
        warnings.append(
            f"WARNING: {OVERRIDE_FLAG} is active. Dataset has {record_count} eligible "
            f"labelled records (advisory minimum {min_records}) and {late_count} positive "
            f"late-delivery records (advisory minimum {min_late}). These thresholds are "
            "conservative engineering gates, not statistical guarantees. Below-threshold "
            "or synthetic results must not be represented as operational model evidence. "
            "Schema validation and temporal split validation still apply."
        )

    if below_any and not allow_below_advisory_threshold:
        raise GuardrailError(
            "refusing to train before fitting any model: dataset has "
            f"{record_count} eligible labelled records (minimum {min_records}) and "
            f"{late_count} positive late-delivery records (minimum {min_late}). "
            f"These are advisory engineering gates, not statistical guarantees. "
            f"Pass {OVERRIDE_FLAG} explicitly to run a below-threshold engineering "
            "experiment and record the override."
        )

    return GuardrailResult(
        record_count=record_count,
        late_count=late_count,
        on_time_count=on_time_count,
        minimum_records=min_records,
        minimum_late_records=min_late,
        below_minimum_records=below_records,
        below_minimum_late_records=below_late,
        override_requested=allow_below_advisory_threshold,
        override_applied=allow_below_advisory_threshold and below_any,
        warnings=tuple(warnings),
    )


def select_threshold_from_validation(
    y_true: Sequence[Any],
    y_prob: Sequence[float],
) -> dict[str, Any]:
    """Select a decision threshold using validation predictions only.

    The threshold maximises positive-class (late) F1 over the observed
    validation probabilities plus the neutral 0.5 candidate. Ties are broken
    deterministically by preferring the higher threshold. This function never
    accepts or reads test data.
    """
    if len(y_true) != len(y_prob):
        raise TrainingError("validation labels and probabilities must have equal length.")
    if len(y_true) == 0:
        raise TrainingError("cannot select a threshold from empty validation data.")

    labels = np.asarray([1 if bool(value) else 0 for value in y_true], dtype=np.int8)
    probabilities = np.asarray([float(value) for value in y_prob], dtype=np.float64)
    candidates = sorted({0.5, *(float(value) for value in probabilities)})

    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in candidates:
        predictions = probabilities >= threshold
        true_positive = int(np.sum((predictions == 1) & (labels == 1)))
        false_positive = int(np.sum((predictions == 1) & (labels == 0)))
        false_negative = int(np.sum((predictions == 0) & (labels == 1)))
        denominator = 2 * true_positive + false_positive + false_negative
        f1 = (2.0 * true_positive / denominator) if denominator > 0 else 0.0
        if f1 > best_f1 or (f1 == best_f1 and threshold > best_threshold):
            best_f1 = f1
            best_threshold = threshold

    return {
        "threshold": float(best_threshold),
        "criterion": "maximum positive-class F1 on validation predictions only",
        "tie_break": "prefer higher threshold",
        "validation_f1": float(best_f1),
        "candidate_count": len(candidates),
    }


def _package_version(package_name: str) -> str | None:
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_commit_sha() -> str | None:
    """Return current git HEAD SHA if available, otherwise ``None``."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    candidate = completed.stdout.strip()
    if re.fullmatch(r"[0-9a-fA-F]{40}", candidate) is None:
        return None
    return candidate


def _dependency_versions() -> dict[str, str | None]:
    return {
        "numpy": _package_version("numpy"),
        "scipy": _package_version("scipy"),
        "scikit-learn": _package_version("scikit-learn"),
        "xgboost": _package_version("xgboost"),
        "joblib": _package_version("joblib"),
    }


def _labels(rows: Sequence[dict[str, Any]]) -> np.ndarray:
    return np.asarray(
        [1 if row["label"]["isLate"] is True else 0 for row in rows],
        dtype=np.int8,
    )


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _validate_run_id(run_id: Any) -> str:
    if type(run_id) is not str or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id) is None:
        raise TrainingError(
            "run_id must contain only letters, digits, '.', '_' or '-' and must not "
            "escape the runs directory."
        )
    return run_id


def _create_run_directory(runs_dir: Path, run_id: str | None, dataset_hash: str) -> tuple[str, Path]:
    runs_dir.mkdir(parents=True, exist_ok=True)
    if run_id is not None:
        safe_run_id = _validate_run_id(run_id)
        run_dir = runs_dir / safe_run_id
        if run_dir.exists():
            raise TrainingError(f"run directory already exists: {run_dir}")
        run_dir.mkdir(parents=True)
        return safe_run_id, run_dir

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = f"{timestamp}-{dataset_hash[:8]}"
    candidate = base
    suffix = 1
    while (runs_dir / candidate).exists():
        suffix += 1
        candidate = f"{base}-{suffix}"
    run_dir = runs_dir / candidate
    run_dir.mkdir(parents=True)
    return candidate, run_dir


def run_training(
    dataset_path: str | Path,
    *,
    training_cutoff: str | date,
    validation_cutoff: str | date,
    allow_below_advisory_threshold: bool = False,
    minimum_records: int = DEFAULT_MIN_RECORDS,
    minimum_late_records: int = DEFAULT_MIN_LATE_RECORDS,
    random_seed: int = model_module.DEFAULT_RANDOM_SEED,
    scale_numeric: bool = True,
    runs_dir: str | Path | None = None,
    run_id: str | None = None,
) -> TrainingResult:
    """Run the deterministic offline training pipeline and save artifacts.

    Test evaluation happens exactly once, only after validation-based model
    selection. This function never installs dependencies, never tunes
    hyperparameters and never uses test data for fitting or selection.
    """
    if type(scale_numeric) is not bool:
        raise TrainingError("scale_numeric must be a boolean.")
    if type(random_seed) is not int or random_seed < 0:
        raise TrainingError("random_seed must be a non-negative integer.")

    path = Path(dataset_path)
    # 1-3: load, strictly validate, fingerprint and enforce guardrails BEFORE
    # any split, preprocessing fit or model fit occurs.
    records = load_dataset(path)
    dataset_hash = dataset_sha256(path)
    guardrails = check_dataset_guardrails(
        records,
        minimum_records=minimum_records,
        minimum_late_records=minimum_late_records,
        allow_below_advisory_threshold=allow_below_advisory_threshold,
    )
    for warning in guardrails.warnings:
        print(warning, file=sys.stderr)

    # 4: deterministic temporal split (schema/class/boundary validation happens
    # inside split_temporal). Test labels are not touched here.
    split = split_temporal(
        records,
        training_cutoff=training_cutoff,
        validation_cutoff=validation_cutoff,
    )

    # 5: freeze preprocessing using training rows only.
    training_feature_rows = [row["features"] for row in split.train]
    preprocessing_spec = fit_preprocessing_spec(
        training_feature_rows,
        scale_numeric=scale_numeric,
    )

    # 6: transform train/validation/test using the frozen training spec. The
    # test features are transformed now, but test labels are not read until the
    # single final evaluation step below.
    train_x = transform_feature_rows(
        training_feature_rows, preprocessing_spec
    )
    validation_x = transform_feature_rows(
        [row["features"] for row in split.validation], preprocessing_spec
    )
    test_x = transform_feature_rows(
        [row["features"] for row in split.test], preprocessing_spec
    )
    if train_x.shape[1] != EXPECTED_OUTPUT_DIMENSION:  # pragma: no cover - invariant
        raise TrainingError(
            f"unexpected transformed feature width {train_x.shape[1]}; expected "
            f"{EXPECTED_OUTPUT_DIMENSION}."
        )

    y_train = _labels(split.train)
    y_validation = _labels(split.validation)

    # 7-8: build and train all models, evaluate validation metrics and select
    # using validation Average Precision. A model that fails to build, fit or
    # produce valid probabilities is marked ineligible rather than scored zero.
    model_configs = {
        name: model_module.get_model_config(name, seed=random_seed)
        for name in model_module.MODEL_ORDER
    }
    model_hyperparameters = {
        name: config["hyperparameters"] for name, config in model_configs.items()
    }
    trained_models: dict[str, Any] = {}
    thresholds: dict[str, float] = {}
    validation_models: dict[str, dict[str, Any]] = {}
    candidates: list[dict[str, Any]] = []

    for name in model_module.MODEL_ORDER:
        entry: dict[str, Any] = {
            "status": "ineligible",
            "reason": None,
            "hyperparameters": model_hyperparameters[name],
            "threshold": None,
            "threshold_selection": None,
            "metrics": None,
        }
        try:
            model = model_module.build_model(name, seed=random_seed)
            model.fit(train_x, y_train)
            validation_probabilities = model_module.predict_late_probabilities(
                model, validation_x
            )
            threshold_info = select_threshold_from_validation(
                y_validation, validation_probabilities
            )
            validation_metric_payload = evaluate_binary_metrics(
                y_validation,
                validation_probabilities,
                threshold=threshold_info["threshold"],
            )
            ap_result = validation_metric_payload["average_precision"]
            if ap_result["value"] is None:
                raise TrainingError(
                    "validation Average Precision is undefined: "
                    f"{ap_result['reason']}"
                )
            entry["status"] = "eligible"
            entry["reason"] = None
            entry["threshold"] = threshold_info["threshold"]
            entry["threshold_selection"] = threshold_info
            entry["metrics"] = validation_metric_payload
            trained_models[name] = model
            thresholds[name] = threshold_info["threshold"]
            candidates.append(
                {
                    "model": name,
                    "validation_average_precision": float(ap_result["value"]),
                    "validation_brier_score": float(
                        validation_metric_payload["brier_score"]["value"]
                    ),
                    "validation_roc_auc": (
                        validation_metric_payload["roc_auc"]["value"]
                    ),
                }
            )
        except model_module.MissingDependencyError as error:
            entry["status"] = "ineligible"
            entry["reason"] = f"dependency unavailable: {error}"
        except (
            model_module.ModelError,
            TrainingError,
            ValueError,
        ) as error:
            entry["status"] = "ineligible"
            entry["reason"] = f"{type(error).__name__}: {error}"
        except Exception as error:  # pragma: no cover - defensive per-model isolation
            entry["status"] = "ineligible"
            entry["reason"] = f"{type(error).__name__}: {error}"
        validation_models[name] = entry

    validation_payload = {
        "positive_class": "isLate=true",
        "primary_selection_metric": "average_precision",
        "threshold_selection": (
            "threshold maximising positive-class F1 on validation predictions only; "
            "ties prefer the higher threshold"
        ),
        "models": validation_models,
    }

    if not candidates:
        reasons = "; ".join(
            f"{name}: {entry['reason']}" for name, entry in validation_models.items()
        )
        raise TrainingError(f"no eligible models could be evaluated ({reasons}).")

    # Deterministic selection: highest validation AP, then lowest validation
    # Brier score, then model name ascending. Test data is not referenced here.
    candidates.sort(
        key=lambda item: (
            -item["validation_average_precision"],
            item["validation_brier_score"],
            item["model"],
        )
    )
    selected_name = candidates[0]["model"]
    selected_model = trained_models[selected_name]
    selected_threshold = thresholds[selected_name]
    model_selection = {
        "primary_metric": "validation.average_precision",
        "higher_is_better": True,
        "tie_break": (
            "highest validation Average Precision, then lowest validation Brier "
            "score, then model name ascending"
        ),
        "candidates": candidates,
        "selected_model": selected_name,
        "selected_validation_threshold": selected_threshold,
        "used_test_data": False,
    }

    # 9: the one and only test evaluation of the selected model, using the
    # validation-selected threshold. y_test is constructed only at this point.
    y_test = _labels(split.test)
    test_probabilities = model_module.predict_late_probabilities(
        selected_model, test_x
    )
    test_metric_payload = evaluate_binary_metrics(
        y_test,
        test_probabilities,
        threshold=selected_threshold,
    )
    test_payload = {
        "selected_model": selected_name,
        "positive_class": "isLate=true",
        "threshold": selected_threshold,
        "threshold_source": (
            "selected on validation predictions only with maximum positive-class F1; "
            "not tuned on test data"
        ),
        "evaluation_policy": (
            "single retrospective final evaluation of the validation-selected model; "
            "never used for preprocessing fitting, model selection, calibration or "
            "threshold tuning"
        ),
        "evaluated_once": True,
        "metrics": test_metric_payload,
    }

    # Save artifacts only after successful validation and the single test pass.
    effective_runs_dir = Path(runs_dir) if runs_dir is not None else DEFAULT_RUNS_DIR
    resolved_run_id, run_dir = _create_run_directory(
        effective_runs_dir, run_id, dataset_hash
    )

    spec_text = serialize_preprocessing_spec(preprocessing_spec)
    (run_dir / "preprocessing_spec.json").write_text(spec_text, encoding="utf-8")

    model_artifact_names: dict[str, str] = {}
    for name in model_module.MODEL_ORDER:
        if name not in trained_models:
            continue
        artifact_name = f"{name}.joblib"
        joblib.dump(trained_models[name], run_dir / artifact_name)
        model_artifact_names[name] = artifact_name

    validation_metrics_path = run_dir / "validation_metrics.json"
    test_metrics_path = run_dir / "test_metrics.json"
    _write_json(validation_metrics_path, validation_payload)
    _write_json(test_metrics_path, test_payload)

    limitations: list[str] = []
    for item in (*SPLIT_LIMITATIONS, *TRAINING_LIMITATIONS):
        if item not in limitations:
            limitations.append(item)

    split_report = split.report
    row_counts = {
        "train": len(split.train),
        "validation": len(split.validation),
        "test": len(split.test),
        "excluded_unavailable": len(split.excluded_unavailable),
    }
    class_distributions = {
        "train": split_report["partitions"]["train"]["class_distribution"],
        "validation": split_report["partitions"]["validation"]["class_distribution"],
        "test": split_report["partitions"]["test"]["class_distribution"],
        "excluded_unavailable": split_report["partitions"]["excluded_unavailable"][
            "class_distribution"
        ],
    }

    manifest: dict[str, Any] = {
        "pipeline_version": PIPELINE_VERSION,
        "run_id": resolved_run_id,
        "created_at_utc": datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
        "git_commit_sha": _git_commit_sha(),
        "dataset_sha256": dataset_hash,
        "dataset_file_name": path.name,
        "schema_version": DATASET_SCHEMA_VERSION,
        "feature_order": list(CANONICAL_FEATURE_ORDER),
        "output_feature_order": list(OUTPUT_FEATURE_NAMES),
        "output_feature_dimension": EXPECTED_OUTPUT_DIMENSION,
        "preprocessing_spec_version": PREPROCESSING_SPEC_VERSION,
        "preprocessing_spec": preprocessing_spec.to_dict(),
        "python_version": platform.python_version(),
        "dependencies": _dependency_versions(),
        "random_seed": random_seed,
        "temporal_cutoffs": {
            "training_cutoff": split_report["cutoffs"]["training_cutoff"],
            "validation_cutoff": split_report["cutoffs"]["validation_cutoff"],
        },
        "split": split_report,
        "row_counts": row_counts,
        "class_distributions": class_distributions,
        "guardrails": guardrails.to_dict(),
        "advisory_threshold_override": {
            "flag": OVERRIDE_FLAG,
            "requested": guardrails.override_requested,
            "applied": guardrails.override_applied,
            "warnings": list(guardrails.warnings),
        },
        "model_configurations": model_configs,
        "model_hyperparameters": model_hyperparameters,
        "model_status": {
            name: {
                "status": validation_models[name]["status"],
                "reason": validation_models[name]["reason"],
            }
            for name in model_module.MODEL_ORDER
        },
        "validation_metrics": validation_payload,
        "model_selection": model_selection,
        "selected_model": selected_name,
        "test_metrics": test_payload,
        "known_limitations": limitations,
        "artifacts": {
            "manifest": "run_manifest.json",
            "validation_metrics": validation_metrics_path.name,
            "test_metrics": test_metrics_path.name,
            "preprocessing_spec": "preprocessing_spec.json",
            "models": model_artifact_names,
            "selected_model": selected_name,
            "selected_model_artifact": model_artifact_names[selected_name],
        },
    }
    _write_json(run_dir / "run_manifest.json", manifest)

    return TrainingResult(
        run_id=resolved_run_id,
        run_dir=run_dir,
        manifest=manifest,
        selected_model=selected_name,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the offline DealBridge P4.1c deterministic training pipeline. "
            "No dependencies are installed and no ONNX export is produced."
        )
    )
    parser.add_argument("--dataset", required=True, help="Path to JSONL training dataset.")
    parser.add_argument(
        "--training-cutoff",
        required=True,
        help="Whole-day YYYY-MM-DD training cutoff (outcomes must complete by it).",
    )
    parser.add_argument(
        "--validation-cutoff",
        required=True,
        help="Whole-day YYYY-MM-DD validation cutoff (validation outcomes must complete by it).",
    )
    parser.add_argument(
        OVERRIDE_FLAG,
        action="store_true",
        dest="allow_below_advisory_threshold",
        help=(
            "Explicitly allow a below-threshold engineering run. Logged in the "
            "manifest with a prominent warning; never bypasses schema or split validation."
        ),
    )
    parser.add_argument(
        "--minimum-records",
        type=int,
        default=DEFAULT_MIN_RECORDS,
        help=f"Advisory minimum labelled records (default {DEFAULT_MIN_RECORDS}).",
    )
    parser.add_argument(
        "--minimum-late-records",
        type=int,
        default=DEFAULT_MIN_LATE_RECORDS,
        help=f"Advisory minimum late positives (default {DEFAULT_MIN_LATE_RECORDS}).",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=model_module.DEFAULT_RANDOM_SEED,
        help=f"Fixed random seed recorded in provenance (default {model_module.DEFAULT_RANDOM_SEED}).",
    )
    parser.add_argument(
        "--no-scale-numeric",
        action="store_true",
        help="Disable training-only numeric standardization in preprocessing.",
    )
    parser.add_argument(
        "--runs-dir",
        default=None,
        help="Output runs directory (defaults to ml/runs).",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional explicit run identifier under the runs directory.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Returns non-zero on guardrail/split/training failure."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        result = run_training(
            args.dataset,
            training_cutoff=args.training_cutoff,
            validation_cutoff=args.validation_cutoff,
            allow_below_advisory_threshold=args.allow_below_advisory_threshold,
            minimum_records=args.minimum_records,
            minimum_late_records=args.minimum_late_records,
            random_seed=args.random_seed,
            scale_numeric=not args.no_scale_numeric,
            runs_dir=args.runs_dir,
            run_id=args.run_id,
        )
    except (
        DatasetValidationError,
        GuardrailError,
        SplitError,
        TrainingError,
        PreprocessingError,
        OSError,
    ) as error:
        print(f"training failed: {error}", file=sys.stderr)
        return 2

    summary = {
        "run_id": result.run_id,
        "run_dir": str(result.run_dir),
        "selected_model": result.selected_model,
        "selected_validation_average_precision": result.manifest[
            "model_selection"
        ]["candidates"][0]["validation_average_precision"],
        "test_evaluated_once": result.manifest["test_metrics"]["evaluated_once"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through CLI tests
    raise SystemExit(main())
