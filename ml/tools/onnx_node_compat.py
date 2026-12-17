"""P4.1e Python/Node.js ONNX Runtime compatibility harness.

This offline tool verifies that the P4.1d ONNX graphs behave identically under
the Python ONNX Runtime (the export environment) and the Node.js
``onnxruntime-node`` binding pinned in ``ml/node-runtime-compat``.

The flow is deliberately transparent and leaves no artifacts behind:

1. Fit deterministic synthetic Logistic Regression, Random Forest and XGBoost
   models with the existing ``dealbridge_ml`` factories. No DealBridge site data
   is read or written.
2. Export each model with ``dealbridge_ml.export.export_model`` into a temporary
   directory (never inside the repository).
3. Run every model through Python ONNX Runtime and record reference labels and
   probabilities, alongside the original scikit-learn/XGBoost predictions.
4. Write a JSON manifest describing the shared graph contract, the encoded
   input matrices, the references and the negative test cases.
5. Spawn the isolated Node verifier (``ml/node-runtime-compat/verify.mjs``),
   which runs the same ONNX files with ``onnxruntime-node`` 1.24.3, compares
   every result and checks the merged results a second time on success.
6. Delete the temporary directory automatically.

This module is intentionally offline/build-time only and is not imported by the
Forge app. Run it with the pinned Python environment documented in
``ml/requirements.txt`` (``ml/.venv-onnx`` locally)::

    python ml/tools/onnx_node_compat.py --node-workspace ml/node-runtime-compat

For the Linux ARM64 CI job add ``--require-platform linux --require-arch arm64``;
the Node verifier then refuses to pass unless the loaded native binding and
ONNX Runtime shared library are actually AArch64 binaries.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

MANIFEST_FORMAT = "dealbridge-onnx-node-compat-v1"
REPORT_FORMAT = "dealbridge-onnx-node-compat-summary-v1"
NODE_REPORT_FORMAT = "dealbridge-onnx-node-compat-report-v1"

DEFAULT_NODE_WORKSPACE = ML_ROOT / "node-runtime-compat"
NODE_ORT_VERSION = "1.24.3"

# Deterministic synthetic inputs. Same style as ml/tests/test_export.py; these
# matrices are never DealBridge site data and prove converter parity only.
SYNTHETIC_SEED = 2026
TRAINING_ROWS = 96
EVALUATION_ROWS = 48

# Float32 probabilities cannot differ between runtimes by more than a few ulps
# of float32 epsilon (~1.19e-7) when the same operators run; observed P4.1d
# differences against scikit-learn were <= 3.4e-7. 1e-5 leaves margin for
# accumulation order and float32 threshold rounding while still catching class
# order swaps (differences ~0.2+) and wrong-model outputs.
PROBABILITY_ATOL = 1e-5
ROW_SUM_ATOL = 1e-5
TOLERANCE_JUSTIFICATION = (
    "Both runtimes execute the same ONNX operators and return float32 "
    "probabilities. Float32 epsilon is ~1.19e-7 and observed cross-runtime/"
    "estimator differences are a few ulps (<= 4e-7). A tolerance of 1e-5 leaves "
    "margin for accumulation order and float32 threshold rounding while staying "
    "far below class-order swaps or wrong-model differences."
)

INVALID_INPUT_CASES: tuple[dict[str, Any], ...] = (
    {
        "case": "feature_width_21",
        "dims": [4, 21],
        "expectedMessageSubstring": "22",
    },
    {
        "case": "feature_width_23",
        "dims": [4, 23],
        "expectedMessageSubstring": "22",
    },
    {
        "case": "feature_rank_3",
        "dims": [4, 22, 1],
        "expectedMessageSubstring": "rank",
    },
)

# Fixed synthetic provenance so repeated runs produce byte-identical exports.
FIXED_TIMESTAMP = "2026-01-01T00:00:00Z"
SYNTHETIC_RUN_ID = "synthetic-node-compat-run"
SYNTHETIC_DATASET_SHA = hashlib.sha256(
    b"dealbridge-synthetic-node-compat-dataset"
).hexdigest()


class OnnxNodeCompatError(RuntimeError):
    """Raised when Python/Node cross-runtime compatibility cannot be proven."""


def _require_python_stack() -> None:
    required = (
        "numpy",
        "onnx",
        "onnxruntime",
        "sklearn",
        "skl2onnx",
        "onnxmltools",
        "xgboost",
    )
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        raise OnnxNodeCompatError(
            "P4.1e compatibility verification requires the pinned offline export "
            f"stack; missing module(s): {', '.join(missing)}. Use the environment "
            "documented in ml/requirements.txt (ml/.venv-onnx locally); no "
            "dependency is installed automatically."
        )


def _synthetic_data():
    """Return deterministic synthetic training and evaluation float32 matrices."""
    import numpy as np

    from dealbridge_ml.preprocess import EXPECTED_OUTPUT_DIMENSION

    rng = np.random.default_rng(SYNTHETIC_SEED)
    training_x = rng.normal(
        size=(TRAINING_ROWS, EXPECTED_OUTPUT_DIMENSION)
    ).astype(np.float32)
    training_y = np.asarray(
        [index % 2 for index in range(TRAINING_ROWS)], dtype=np.int8
    )
    evaluation_x = rng.normal(
        size=(EVALUATION_ROWS, EXPECTED_OUTPUT_DIMENSION)
    ).astype(np.float32)
    return training_x, training_y, evaluation_x


def _encode_matrix(matrix: Any) -> dict[str, Any]:
    """Encode a float32 matrix as base64 little-endian bytes for exact transport."""
    rows, columns = int(matrix.shape[0]), int(matrix.shape[1])
    data = matrix.astype("<f4", copy=False).tobytes(order="C")
    return {
        "rows": rows,
        "columns": columns,
        "featuresBase64": base64.b64encode(data).decode("ascii"),
    }


def _python_ort_session_contract(session: Any, contract: dict[str, Any]) -> dict[str, Any]:
    """Validate and describe Python ORT session metadata against the contract."""
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    expected_input = contract["input"]
    expected_outputs = contract["outputs"]

    if len(inputs) != 1 or inputs[0].name != expected_input["name"]:
        raise OnnxNodeCompatError(
            f"Python ONNX Runtime input names {[i.name for i in inputs]} do not match contract."
        )
    if inputs[0].type != "tensor(float)" or list(inputs[0].shape) != expected_input["shape"]:
        raise OnnxNodeCompatError(
            f"Python ONNX Runtime input metadata {(inputs[0].type, inputs[0].shape)} "
            f"does not match contract {(expected_input['type'], expected_input['shape'])}."
        )
    if [o.name for o in outputs] != [o["name"] for o in expected_outputs]:
        raise OnnxNodeCompatError(
            f"Python ONNX Runtime output names {[o.name for o in outputs]} do not match contract."
        )
    expected_types = {"label": "tensor(int64)", "probabilities": "tensor(float)"}
    for output, expected in zip(outputs, expected_outputs):
        if output.type != expected_types[expected["name"]]:
            raise OnnxNodeCompatError(
                f"Python ONNX Runtime output {output.name!r} has type {output.type!r}; "
                f"expected {expected_types[expected['name']]!r}."
            )
        if list(output.shape) != expected["shape"]:
            raise OnnxNodeCompatError(
                f"Python ONNX Runtime output {output.name!r} has shape {list(output.shape)}; "
                f"expected {expected['shape']}."
            )

    return {
        "inputs": [
            {
                "name": item.name,
                "type": item.type,
                "rank": len(item.shape),
                "shape": list(item.shape),
            }
            for item in inputs
        ],
        "outputs": [
            {
                "name": item.name,
                "type": item.type,
                "rank": len(item.shape),
                "shape": list(item.shape),
            }
            for item in outputs
        ],
    }


def _run_python_ort_matrix(
    session: Any,
    matrix: Any,
    model_name: str,
    case_name: str,
    expected_dimension: int,
) -> tuple[list[int], list[list[float]]]:
    """Run one matrix through Python ORT and validate output dtypes/shapes."""
    import numpy as np

    rows = int(matrix.shape[0])
    raw_outputs = session.run(None, {"features": matrix})
    if not isinstance(raw_outputs, (list, tuple)) or len(raw_outputs) != 2:
        raise OnnxNodeCompatError(
            f"{model_name} {case_name}: Python ORT returned unexpected output count."
        )
    labels, probabilities = raw_outputs
    if labels.dtype != np.int64 or labels.shape != (rows,):
        raise OnnxNodeCompatError(
            f"{model_name} {case_name}: expected int64 labels of shape {(rows,)}, "
            f"got {labels.dtype} {labels.shape}."
        )
    if probabilities.dtype != np.float32 or probabilities.shape != (rows, 2):
        raise OnnxNodeCompatError(
            f"{model_name} {case_name}: expected float32 probabilities of shape "
            f"{(rows, 2)}, got {probabilities.dtype} {probabilities.shape}."
        )
    if not np.all(np.isfinite(probabilities)):
        raise OnnxNodeCompatError(
            f"{model_name} {case_name}: Python ORT returned non-finite probabilities."
        )
    if matrix.shape[1] != expected_dimension:  # pragma: no cover - invariant
        raise OnnxNodeCompatError("internal: matrix width does not match feature dimension.")
    return (
        [int(value) for value in labels.tolist()],
        [[float(first), float(second)] for first, second in probabilities.tolist()],
    )


def _assert_python_parity(
    model_name: str,
    case_name: str,
    labels: list[int],
    probabilities: list[list[float]],
    sklearn_labels: list[int],
    sklearn_probabilities: Any,
    positive_probabilities: Any,
) -> dict[str, Any]:
    """Verify Python ORT against the fitted estimator and return metrics."""
    import numpy as np

    ort_probabilities = np.asarray(probabilities, dtype=np.float64)
    estimator_probabilities = np.asarray(sklearn_probabilities, dtype=np.float64)
    positive_reference = np.asarray(positive_probabilities, dtype=np.float64)
    rows = len(labels)

    if ort_probabilities.shape != (rows, 2) or estimator_probabilities.shape != (rows, 2):
        raise OnnxNodeCompatError(f"{model_name} {case_name}: probability shape mismatch.")
    label_parity = labels == sklearn_labels
    argmax_labels = (ort_probabilities[:, 1] > ort_probabilities[:, 0]).astype(int).tolist()
    labels_match_argmax = labels == argmax_labels
    positive_match = np.all(
        np.abs(ort_probabilities[:, 1] - positive_reference) <= PROBABILITY_ATOL
    )
    max_diff = float(np.max(np.abs(ort_probabilities - estimator_probabilities))) if rows else 0.0
    row_sum_error = (
        float(np.max(np.abs(ort_probabilities.sum(axis=1) - 1.0))) if rows else 0.0
    )

    problems: list[str] = []
    if not label_parity:
        problems.append("labels differ from scikit-learn/XGBoost")
    if not labels_match_argmax:
        problems.append("labels do not match probability argmax")
    if not positive_match:
        problems.append("positive isLate class is not probability column 1")
    if max_diff > PROBABILITY_ATOL:
        problems.append(
            f"probability difference vs scikit-learn/XGBoost {max_diff} exceeds tolerance {PROBABILITY_ATOL}"
        )
    if row_sum_error > ROW_SUM_ATOL:
        problems.append(f"probability row sum error {row_sum_error} exceeds tolerance {ROW_SUM_ATOL}")
    if problems:
        raise OnnxNodeCompatError(f"{model_name} {case_name}: {'; '.join(problems)}.")

    return {
        "labelParityVsSklearn": label_parity,
        "labelsMatchArgmax": labels_match_argmax,
        "positiveClassColumn1Match": bool(positive_match),
        "maxAbsDiffVsSklearn": max_diff,
        "maxRowSumError": row_sum_error,
    }


def _python_empty_batch(session: Any, model_name: str, expected_dimension: int) -> dict[str, Any]:
    """Probe Python ORT's empty-batch behavior so Node can be checked for consistency."""
    import numpy as np

    empty = np.zeros((0, expected_dimension), dtype=np.float32)
    try:
        raw_outputs = session.run(None, {"features": empty})
    except Exception as error:  # noqa: BLE001 - runtime behavior is recorded
        return {
            "supported": False,
            "error": f"{type(error).__name__}: {error}",
        }
    labels, probabilities = raw_outputs
    if labels.shape != (0,) or probabilities.shape != (0, 2):
        raise OnnxNodeCompatError(
            f"{model_name} empty batch: Python ORT returned unexpected shapes "
            f"{labels.shape} and {probabilities.shape}."
        )
    return {
        "supported": True,
        "labelShape": list(labels.shape),
        "probabilitiesShape": list(probabilities.shape),
    }


def _python_invalid_inputs(
    session: Any,
    cases: list[dict[str, Any]],
    model_name: str,
) -> list[dict[str, Any]]:
    """Verify Python ORT rejects invalid feature dimensions with clear errors."""
    import numpy as np

    results: list[dict[str, Any]] = []
    for test_case in cases:
        dims = list(test_case["dims"])
        array = np.zeros(tuple(dims), dtype=np.float32)
        rejected = False
        message = ""
        try:
            session.run(None, {"features": array})
        except Exception as error:  # noqa: BLE001 - rejection is the expected behavior
            rejected = True
            message = f"{type(error).__name__}: {error}"
        if not rejected:
            raise OnnxNodeCompatError(
                f"{model_name} invalid input {test_case['case']} with dims {dims} was accepted unexpectedly."
            )
        if test_case["expectedMessageSubstring"].lower() not in message.lower():
            raise OnnxNodeCompatError(
                f"{model_name} invalid input {test_case['case']}: expected error message "
                f"to contain {test_case['expectedMessageSubstring']!r}, got: {message}"
            )
        results.append(
            {
                "case": test_case["case"],
                "dims": dims,
                "rejected": True,
                "message": message,
            }
        )
    return results


def _build_bundle(bundle_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Fit/export synthetic models, run Python references and write the manifest.

    Returns ``(manifest, python_metrics, python_runtime)``.
    """
    _require_python_stack()
    import numpy as np
    import onnx
    import onnxmltools
    import onnxruntime as ort
    import sklearn
    import skl2onnx
    import xgboost

    from dealbridge_ml.export import export_model
    from dealbridge_ml.models import (
        DEFAULT_RANDOM_SEED,
        MODEL_ORDER,
        build_model,
        predict_late_probabilities,
    )
    from dealbridge_ml.preprocess import EXPECTED_OUTPUT_DIMENSION

    if ort.__version__ != NODE_ORT_VERSION:
        raise OnnxNodeCompatError(
            f"Python onnxruntime must be pinned to {NODE_ORT_VERSION} for this "
            f"cross-runtime comparison; found {ort.__version__}."
        )

    training_x, training_y, evaluation_x = _synthetic_data()
    single_x = evaluation_x[:1].copy()

    contract: dict[str, Any] = {
        "expectedModels": list(MODEL_ORDER),
        "input": {
            "name": "features",
            "type": "float32",
            "rank": 2,
            "shape": [None, EXPECTED_OUTPUT_DIMENSION],
        },
        "outputs": [
            {"name": "label", "type": "int64", "rank": 1, "shape": [None]},
            {
                "name": "probabilities",
                "type": "float32",
                "rank": 2,
                "shape": [None, 2],
            },
        ],
        "positiveClassIndex": 1,
        "probabilityAtol": PROBABILITY_ATOL,
        "rowSumAtol": ROW_SUM_ATOL,
        "toleranceJustification": TOLERANCE_JUSTIFICATION,
        "invalidInputs": [dict(case) for case in INVALID_INPUT_CASES],
    }

    model_manifests: dict[str, Any] = {}
    python_metrics: dict[str, Any] = {}
    empty_behaviors: list[tuple[str, dict[str, Any]]] = []

    for model_name in MODEL_ORDER:
        model = build_model(model_name, seed=DEFAULT_RANDOM_SEED)
        model.fit(training_x, training_y)
        result = export_model(
            model,
            model_name,
            training_run_id=SYNTHETIC_RUN_ID,
            dataset_sha256=SYNTHETIC_DATASET_SHA,
            created_at_utc=FIXED_TIMESTAMP,
            output_path=bundle_dir / f"{model_name}.onnx",
        )
        session = ort.InferenceSession(
            result.onnx_bytes, providers=["CPUExecutionProvider"]
        )
        session_contract = _python_ort_session_contract(session, contract)
        python_metrics[model_name] = {}

        python_references: dict[str, Any] = {}
        sklearn_references: dict[str, Any] = {}
        for case_name, matrix in (("multi", evaluation_x), ("single", single_x)):
            labels, probabilities = _run_python_ort_matrix(
                session,
                matrix,
                model_name,
                case_name,
                EXPECTED_OUTPUT_DIMENSION,
            )
            sklearn_labels = [int(value) for value in np.asarray(model.predict(matrix)).ravel()]
            sklearn_probabilities_array = np.asarray(
                model.predict_proba(matrix), dtype=np.float64
            )
            sklearn_probabilities = [
                [float(first), float(second)]
                for first, second in sklearn_probabilities_array.tolist()
            ]
            positive_probabilities = np.asarray(
                predict_late_probabilities(model, matrix), dtype=np.float64
            )
            python_metrics[model_name][case_name] = _assert_python_parity(
                model_name,
                case_name,
                labels,
                probabilities,
                sklearn_labels,
                sklearn_probabilities_array,
                positive_probabilities,
            )
            python_references[case_name] = {
                "labels": labels,
                "probabilities": probabilities,
            }
            sklearn_references[case_name] = {
                "labels": sklearn_labels,
                "probabilities": sklearn_probabilities,
                "positiveProbabilities": [float(value) for value in positive_probabilities],
            }

        empty_behavior = _python_empty_batch(
            session, model_name, EXPECTED_OUTPUT_DIMENSION
        )
        empty_behaviors.append((model_name, empty_behavior))
        invalid_inputs = _python_invalid_inputs(
            session, contract["invalidInputs"], model_name
        )

        model_manifests[model_name] = {
            "file": f"{model_name}.onnx",
            "sha256": result.sha256,
            "sizeBytes": result.size_bytes,
            "export": {
                "irVersion": result.summary["ir_version"],
                "mainOpset": result.summary["main_opset"],
                "mlOpset": result.summary["ml_opset"],
                "mlOperators": result.summary["ml_operators"],
            },
            "pythonOrt": {
                "session": session_contract,
                "multi": python_references["multi"],
                "single": python_references["single"],
                "empty": empty_behavior,
                "invalidInputs": invalid_inputs,
            },
            "sklearn": sklearn_references,
        }

    # Both runtimes must see one consistent empty-batch behavior for all models.
    supported_flags = {behavior["supported"] for _, behavior in empty_behaviors}
    if len(supported_flags) != 1:
        raise OnnxNodeCompatError(
            "Python ONNX Runtime empty-batch behavior differs between model families."
        )
    first_behavior = empty_behaviors[0][1]
    if first_behavior["supported"]:
        contract["emptyBatch"] = {
            "supported": True,
            "labelShape": first_behavior["labelShape"],
            "probabilitiesShape": first_behavior["probabilitiesShape"],
        }
        for model_name, behavior in empty_behaviors:
            if (
                behavior.get("labelShape") != first_behavior["labelShape"]
                or behavior.get("probabilitiesShape") != first_behavior["probabilitiesShape"]
            ):
                raise OnnxNodeCompatError(
                    f"{model_name} empty-batch shapes differ from other model families."
                )
    else:
        contract["emptyBatch"] = {
            "supported": False,
            "error": first_behavior["error"],
        }

    manifest = {
        "format": MANIFEST_FORMAT,
        "description": (
            "Deterministic synthetic P4.1e ONNX Runtime compatibility bundle. "
            "Generated in a system temporary directory, consumed by "
            "ml/node-runtime-compat/verify.mjs and deleted afterwards. Not "
            "DealBridge site data."
        ),
        "synthetic": {
            "seed": SYNTHETIC_SEED,
            "modelSeed": int(DEFAULT_RANDOM_SEED),
            "trainingRows": TRAINING_ROWS,
            "evaluationRows": EVALUATION_ROWS,
            "featureDimension": EXPECTED_OUTPUT_DIMENSION,
            "positiveClass": "isLate=true",
        },
        "contract": contract,
        "matrices": {
            "multi": _encode_matrix(evaluation_x),
            "single": _encode_matrix(single_x),
        },
        "models": model_manifests,
    }
    python_runtime = {
        "pythonVersion": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": sys.platform,
        "machine": platform.machine(),
        "onnxruntimeVersion": ort.__version__,
        "onnxVersion": onnx.__version__,
        "scikitLearnVersion": sklearn.__version__,
        "xgboostVersion": xgboost.__version__,
        "skl2onnxVersion": skl2onnx.__version__,
        "onnxmltoolsVersion": onnxmltools.__version__,
        "numpyVersion": np.__version__,
    }
    return manifest, python_metrics, python_runtime


def run_compatibility_suite(
    node_workspace: str | Path | None = None,
    *,
    require_platform: str | None = None,
    require_arch: str | None = None,
    timeout_seconds: int = 300,
) -> dict[str, Any]:
    """Run the full synthetic Python/Node ONNX Runtime compatibility suite.

    The temporary ONNX bundle is created under the system temporary directory
    and removed before this function returns. Raises :class:`OnnxNodeCompatError`
    on any contract, parity, architecture or cleanup failure.
    """
    workspace = Path(node_workspace) if node_workspace is not None else DEFAULT_NODE_WORKSPACE
    workspace = workspace.resolve()
    verify_script = workspace / "verify.mjs"
    if not verify_script.is_file():
        raise OnnxNodeCompatError(f"Node verifier not found at {verify_script}.")
    if not (workspace / "node_modules" / "onnxruntime-node" / "package.json").is_file():
        raise OnnxNodeCompatError(
            "The isolated Node compatibility workspace dependencies are not installed. "
            "From the repository root run: npm ci --prefix ml/node-runtime-compat"
        )
    node_executable = shutil.which("node")
    if node_executable is None:
        raise OnnxNodeCompatError("Node.js executable was not found on PATH.")

    bundle_path: Path | None = None
    node_report: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="dealbridge-onnx-node-compat-") as temporary_dir:
        bundle_path = Path(temporary_dir)
        manifest, python_metrics, python_runtime = _build_bundle(bundle_path)
        (bundle_path / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )

        command = [node_executable, str(verify_script), "--bundle", str(bundle_path)]
        if require_platform:
            command.extend(["--require-platform", require_platform])
        if require_arch:
            command.extend(["--require-arch", require_arch])
        completed = None
        try:
            completed = subprocess.run(
                command,
                cwd=str(workspace),
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
                env={**os.environ, "NO_COLOR": "1"},
            )
        except subprocess.TimeoutExpired as error:
            raise OnnxNodeCompatError(
                f"Node ONNX Runtime verification timed out after {timeout_seconds}s."
            ) from error
        if completed.returncode != 0:
            details = completed.stderr.strip() or completed.stdout.strip()
            raise OnnxNodeCompatError(
                f"Node ONNX Runtime verification failed (exit {completed.returncode}):\n{details}"
            )
        try:
            node_report = json.loads(completed.stdout)
        except json.JSONDecodeError as error:
            raise OnnxNodeCompatError(
                "Node verifier did not return valid JSON. stdout preview: "
                f"{completed.stdout[:1000]!r}; stderr: {completed.stderr[:1000]!r}"
            ) from error

    if bundle_path is None or bundle_path.exists():
        raise OnnxNodeCompatError(
            "Temporary ONNX compatibility bundle was not removed after the run."
        )
    if node_report.get("format") != NODE_REPORT_FORMAT:
        raise OnnxNodeCompatError(
            f"Unexpected Node report format {node_report.get('format')!r}."
        )

    # Defensive re-check of the Node report before returning success.
    node_models = node_report.get("models", {})
    if set(node_models) != set(manifest["contract"]["expectedModels"]):
        raise OnnxNodeCompatError("Node report does not cover every expected model family.")
    for model_name, model_report in node_models.items():
        for case_name in ("multi", "single"):
            case_report = model_report.get(case_name, {})
            required_true = (
                "labelParityVsPythonOrt",
                "labelParityVsSklearn",
                "labelsMatchArgmax",
                "probabilitiesFinite",
                "positiveClassColumn1Match",
            )
            if not all(case_report.get(key) is True for key in required_true):
                raise OnnxNodeCompatError(
                    f"{model_name} {case_name}: Node report contains a failed parity check."
                )
            if case_report.get("maxAbsDiffVsPythonOrt", 1.0) > PROBABILITY_ATOL:
                raise OnnxNodeCompatError(
                    f"{model_name} {case_name}: Node probability difference vs Python exceeds tolerance."
                )
            if case_report.get("maxAbsDiffVsSklearn", 1.0) > PROBABILITY_ATOL:
                raise OnnxNodeCompatError(
                    f"{model_name} {case_name}: Node probability difference vs estimator exceeds tolerance."
                )
            if case_report.get("maxRowSumError", 1.0) > ROW_SUM_ATOL:
                raise OnnxNodeCompatError(
                    f"{model_name} {case_name}: Node probability row sums exceed tolerance."
                )
        if not model_report.get("empty", {}).get("matchesPythonOrt"):
            raise OnnxNodeCompatError(f"{model_name}: Node empty-batch behavior differs from Python.")
        if not all(item.get("rejected") is True for item in model_report.get("invalidInputs", [])):
            raise OnnxNodeCompatError(f"{model_name}: Node invalid-input rejection check failed.")

    models_report: dict[str, Any] = {}
    for model_name in manifest["contract"]["expectedModels"]:
        model_manifest = manifest["models"][model_name]
        models_report[model_name] = {
            "file": model_manifest["file"],
            "sha256": model_manifest["sha256"],
            "export": model_manifest["export"],
            "pythonOrt": {
                "session": model_manifest["pythonOrt"]["session"],
                "empty": model_manifest["pythonOrt"]["empty"],
                "invalidInputs": model_manifest["pythonOrt"]["invalidInputs"],
                "parity": python_metrics[model_name],
            },
            "node": node_models[model_name],
        }

    return {
        "format": REPORT_FORMAT,
        "modelFamilies": list(manifest["contract"]["expectedModels"]),
        "synthetic": manifest["synthetic"],
        "contract": manifest["contract"],
        "python": python_runtime,
        "node": node_report["runtime"],
        "models": models_report,
        "temporaryBundle": {
            "location": "system temporary directory (never inside the repository)",
            "removedAfterRun": True,
        },
        "allChecksPassed": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run P4.1e synthetic Python/Node ONNX Runtime compatibility verification. "
            "Temporary ONNX files are created in the system temp directory and removed."
        )
    )
    parser.add_argument(
        "--node-workspace",
        default=None,
        help="Path to the isolated Node workspace (default: ml/node-runtime-compat).",
    )
    parser.add_argument(
        "--require-platform",
        default=None,
        help="Fail unless process.platform matches (for example 'linux').",
    )
    parser.add_argument(
        "--require-arch",
        default=None,
        help="Fail unless the Node process and native libraries match (for example 'arm64').",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=300,
        help="Timeout for the Node verifier subprocess (default 300).",
    )
    parser.add_argument(
        "--report-file",
        default=None,
        help="Optional path to write the JSON compatibility report.",
    )
    args = parser.parse_args(argv)

    try:
        report = run_compatibility_suite(
            args.node_workspace,
            require_platform=args.require_platform,
            require_arch=args.require_arch,
            timeout_seconds=args.timeout_seconds,
        )
    except OnnxNodeCompatError as error:
        print(f"ONNX Node runtime compatibility verification failed: {error}", file=sys.stderr)
        return 2

    text = json.dumps(report, indent=2, sort_keys=True)
    if args.report_file:
        report_path = Path(args.report_file)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through CLI and tests
    raise SystemExit(main())
