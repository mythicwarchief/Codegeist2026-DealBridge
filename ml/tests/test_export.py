"""ONNX export tests for P4.1d.

Every model in this file is fitted on a small deterministic synthetic matrix
built inside the test session. Nothing here touches the eight exported site
records, the synthetic schema fixture used elsewhere, or any operational
DealBridge data, and no result is evidence of real-world model performance.

The tests assert the shared graph contract (input/output names, dtypes, shapes),
the opset/IR policy, provenance metadata, ONNX checker acceptance, ONNX Runtime
parity against the fitted scikit-learn/XGBoost estimators and the rejection paths
for invalid or unsupported inputs.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

# The export stack only exists in the isolated offline environment documented in
# ml/requirements.txt. Skip the whole module (rather than fail) elsewhere.
onnx = pytest.importorskip("onnx", reason="ONNX export tests require the pinned export environment")

from dealbridge_ml import models as model_module  # noqa: E402
from dealbridge_ml.export import (  # noqa: E402
    EXPECTED_ML_OPERATOR,
    EXPORT_FORMAT_VERSION,
    INPUT_NAME,
    LABEL_OUTPUT_NAME,
    MAX_ONNX_IR_VERSION,
    MAX_SUPPORTED_ML_OPSET,
    MIN_SUPPORTED_ML_OPSET,
    ML_DOMAIN,
    ONNX_MAIN_OPSET,
    POSITIVE_CLASS,
    PROBABILITY_OUTPUT_NAME,
    ExportError,
    GraphValidationError,
    UnsupportedModelError,
    export_model,
    export_models,
    validate_onnx_model,
)
from dealbridge_ml.models import (  # noqa: E402
    DEFAULT_RANDOM_SEED,
    MODEL_ORDER,
    build_model,
)
from dealbridge_ml.preprocess import (  # noqa: E402
    CANONICAL_FEATURE_ORDER,
    EXPECTED_OUTPUT_DIMENSION,
    OUTPUT_FEATURE_NAMES,
    PREPROCESSING_SPEC_VERSION,
)
from dealbridge_ml.schema import DATASET_SCHEMA_VERSION  # noqa: E402

FIXED_TIMESTAMP = "2026-01-01T00:00:00Z"
FIXED_RUN_ID = "synthetic-export-run-001"
DATASET_SHA = hashlib.sha256(b"dealbridge-synthetic-export-test-dataset").hexdigest()
SYNTHETIC_ROW_COUNT = 96


def synthetic_training_data() -> tuple[np.ndarray, np.ndarray]:
    """Return a deterministic synthetic matrix and balanced labels."""
    rng = np.random.default_rng(2026)
    features = rng.normal(size=(SYNTHETIC_ROW_COUNT, EXPECTED_OUTPUT_DIMENSION)).astype(
        np.float32
    )
    labels = np.asarray([index % 2 for index in range(SYNTHETIC_ROW_COUNT)], dtype=np.int8)
    return features, labels


@pytest.fixture(scope="module")
def fitted_models() -> dict[str, object]:
    """Fit one model per available family once for the whole module."""
    features, labels = synthetic_training_data()
    fitted: dict[str, object] = {}
    for name in MODEL_ORDER:
        if name == "xgboost" and not model_module.xgboost_available():
            continue
        model = build_model(name, seed=DEFAULT_RANDOM_SEED)
        model.fit(features, labels)
        fitted[name] = model
    return fitted


@pytest.fixture(scope="module")
def exports(fitted_models: dict[str, object]) -> dict[str, object]:
    """Export every fitted family once with fixed synthetic provenance."""
    return {
        name: export_model(
            model,
            name,
            training_run_id=FIXED_RUN_ID,
            dataset_sha256=DATASET_SHA,
            created_at_utc=FIXED_TIMESTAMP,
        )
        for name, model in fitted_models.items()
    }


def _exported(exports: dict[str, object], name: str):
    if name not in exports:
        pytest.skip(f"{name} is not available in this environment")
    return exports[name]


def test_export_registry_matches_the_three_model_families():
    assert set(EXPECTED_ML_OPERATOR) == set(MODEL_ORDER)


@pytest.mark.parametrize("name", list(MODEL_ORDER))
def test_export_produces_the_shared_graph_contract(exports, name):
    result = _exported(exports, name)
    summary = result.summary

    # Opset and IR policy: main opset 21, a compatible ai.onnx.ml opset, one
    # entry per domain (converter duplicates removed) and IR <= 13.
    assert summary["opsets"] == [
        {"domain": "", "version": ONNX_MAIN_OPSET},
        {"domain": ML_DOMAIN, "version": summary["ml_opset"]},
    ]
    assert summary["main_opset"] == ONNX_MAIN_OPSET == 21
    assert MIN_SUPPORTED_ML_OPSET <= summary["ml_opset"] <= MAX_SUPPORTED_ML_OPSET < 5
    assert 1 <= summary["ir_version"] <= MAX_ONNX_IR_VERSION

    # Shared input/output contract, identical for all three families.
    assert summary["inputs"] == [
        {"name": INPUT_NAME, "elem_type": "float", "shape": [None, 22]}
    ]
    assert summary["outputs"] == [
        {"name": LABEL_OUTPUT_NAME, "elem_type": "int64", "shape": [None]},
        {"name": PROBABILITY_OUTPUT_NAME, "elem_type": "float", "shape": [None, 2]},
    ]

    # The graph must be the single model operator and nothing else, which is how
    # "preprocessing stays external" is enforced mechanically.
    assert summary["node_count"] == 1
    assert summary["default_domain_operator_count"] == 0
    assert summary["ml_operators"] == [EXPECTED_ML_OPERATOR[name]]

    assert summary["producer_name"] == "dealbridge-ml"
    assert summary["producer_version"] == EXPORT_FORMAT_VERSION
    assert summary["graph_name"] == f"dealbridge_{name}"

    # The validated graph must be accepted by the checker with shape inference,
    # and re-validating it must be stable.
    onnx.checker.check_model(result.model_proto, full_check=True)
    revalidated = validate_onnx_model(deepcopy(result.model_proto))
    for key in ("opsets", "main_opset", "ml_opset", "ir_version", "inputs", "outputs", "ml_operators", "metadata"):
        assert revalidated[key] == summary[key]

    # The reported digest and size describe exactly the validated bytes.
    assert result.sha256 == hashlib.sha256(result.onnx_bytes).hexdigest()
    assert result.size_bytes == len(result.onnx_bytes)


@pytest.mark.parametrize("name", list(MODEL_ORDER))
def test_export_records_provenance_metadata(exports, name):
    metadata = _exported(exports, name).summary["metadata"]

    assert metadata["dealbridge.export_format_version"] == EXPORT_FORMAT_VERSION
    assert metadata["dealbridge.created_at_utc"] == FIXED_TIMESTAMP
    assert metadata["dealbridge.model_type"] == name
    assert metadata["dealbridge.model_library"] == model_module.MODEL_LIBRARIES[name]
    assert metadata["dealbridge.dataset_schema_version"] == DATASET_SCHEMA_VERSION
    assert (
        metadata["dealbridge.preprocessing_spec_version"]
        == PREPROCESSING_SPEC_VERSION
    )
    assert metadata["dealbridge.preprocessing_location"].startswith("external")
    assert json.loads(metadata["dealbridge.input_feature_order"]) == list(
        CANONICAL_FEATURE_ORDER
    )
    assert json.loads(metadata["dealbridge.output_feature_order"]) == list(
        OUTPUT_FEATURE_NAMES
    )
    assert metadata["dealbridge.output_feature_dimension"] == "22"
    assert metadata["dealbridge.input_feature_count"] == "22"
    assert metadata["dealbridge.positive_class"] == POSITIVE_CLASS == "isLate=true"
    assert metadata["dealbridge.positive_class_index"] == "1"
    assert metadata["dealbridge.training_run_id"] == FIXED_RUN_ID
    assert metadata["dealbridge.dataset_sha256"] == DATASET_SHA
    assert metadata["dealbridge.random_state"] == str(DEFAULT_RANDOM_SEED)

    # Library versions are recorded where the package is present.
    for key in (
        "dealbridge.python_version",
        "dealbridge.numpy_version",
        "dealbridge.scikit_learn_version",
        "dealbridge.onnx_version",
        "dealbridge.skl2onnx_version",
        "dealbridge.onnxruntime_version",
    ):
        assert metadata[key] and metadata[key] != "unknown"

    # Documented converter behaviour: skl2onnx is asked for opset 21 directly;
    # onnxmltools 1.17.0 caps at 15 and its ML-only graph is normalized to 21.
    if name == "xgboost":
        assert metadata["dealbridge.xgboost_version"] != "unknown"
        assert metadata["dealbridge.onnxmltools_version"] != "unknown"
        assert metadata["dealbridge.converter_main_opset_requested"] == "15"
        assert metadata["dealbridge.converter_main_opset_normalized"] == "true"
    else:
        assert metadata["dealbridge.converter_main_opset_requested"] == "21"
        assert metadata["dealbridge.converter_main_opset_normalized"] == "false"


@pytest.mark.parametrize("name", list(MODEL_ORDER))
def test_exported_graph_matches_the_fitted_estimator(exports, fitted_models, name, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    result = _exported(exports, name)
    model = fitted_models[name]
    features, _ = synthetic_training_data()

    session = ort.InferenceSession(
        result.onnx_bytes, providers=["CPUExecutionProvider"]
    )
    assert [item.name for item in session.get_inputs()] == [INPUT_NAME]
    labels, probabilities = session.run(None, {INPUT_NAME: features})

    assert labels.dtype == np.int64
    assert probabilities.dtype == np.float32
    assert labels.shape == (len(features),)
    assert probabilities.shape == (len(features), 2)
    np.testing.assert_array_equal(labels, model.predict(features))
    np.testing.assert_allclose(
        probabilities, np.asarray(model.predict_proba(features), dtype=np.float32),
        rtol=0.0, atol=1e-5,
    )
    np.testing.assert_allclose(
        probabilities.sum(axis=1), np.ones(len(features), dtype=np.float32), atol=1e-6
    )
    # Positive isLate class is column 1, the same column the training pipeline
    # uses through dealbridge_ml.models.predict_late_probabilities.
    np.testing.assert_allclose(
        probabilities[:, 1],
        model_module.predict_late_probabilities(model, features),
        rtol=0.0,
        atol=1e-5,
    )

    # Writing the exact validated bytes must reproduce them bit for bit.
    target = tmp_path / "nested" / f"{name}.onnx"
    written = export_model(
        model,
        name,
        training_run_id=FIXED_RUN_ID,
        dataset_sha256=DATASET_SHA,
        created_at_utc=FIXED_TIMESTAMP,
        output_path=target,
    )
    assert target.read_bytes() == result.onnx_bytes == written.onnx_bytes
    assert hashlib.sha256(target.read_bytes()).hexdigest() == result.sha256
    assert target.stat().st_size == result.size_bytes == len(result.onnx_bytes)


def test_export_is_deterministic_for_fixed_provenance(fitted_models):
    model = fitted_models["logistic_regression"]
    first = export_model(
        model,
        "logistic_regression",
        training_run_id=FIXED_RUN_ID,
        dataset_sha256=DATASET_SHA,
        created_at_utc=FIXED_TIMESTAMP,
    )
    second = export_model(
        model,
        "logistic_regression",
        training_run_id=FIXED_RUN_ID,
        dataset_sha256=DATASET_SHA,
        created_at_utc=FIXED_TIMESTAMP,
    )
    assert first.onnx_bytes == second.onnx_bytes
    assert first.sha256 == second.sha256

    # Different provenance must be visible in metadata and change the bytes.
    other = export_model(
        model,
        "logistic_regression",
        training_run_id="synthetic-export-run-002",
        dataset_sha256=DATASET_SHA,
        created_at_utc=FIXED_TIMESTAMP,
    )
    assert other.onnx_bytes != first.onnx_bytes
    assert (
        other.summary["metadata"]["dealbridge.training_run_id"]
        == "synthetic-export-run-002"
    )
    assert other.summary["metadata"]["dealbridge.dataset_sha256"] == DATASET_SHA


@pytest.mark.parametrize("name", list(MODEL_ORDER))
def test_export_rejects_unfitted_models(name):
    if name == "xgboost" and not model_module.xgboost_available():
        pytest.skip("xgboost is not available in this environment")
    with pytest.raises(ExportError, match="not fitted"):
        export_model(build_model(name), name, created_at_utc=FIXED_TIMESTAMP)


def test_export_rejects_unknown_and_mismatched_estimators(fitted_models):
    with pytest.raises(UnsupportedModelError, match="unknown model"):
        export_model(fitted_models["logistic_regression"], "not_a_model")

    # A valid estimator exported under the wrong family name is refused.
    with pytest.raises(UnsupportedModelError, match="expected scikit-learn.ensemble"):
        export_model(fitted_models["logistic_regression"], "random_forest")

    from sklearn.dummy import DummyClassifier

    features, labels = synthetic_training_data()
    dummy = DummyClassifier(strategy="most_frequent").fit(features, labels)
    with pytest.raises(UnsupportedModelError, match="Only the three registered"):
        export_model(dummy, "logistic_regression")


def test_export_rejects_wrong_feature_count_and_class_order():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(7)
    features = rng.normal(size=(40, 3)).astype(np.float32)
    labels = np.asarray([index % 2 for index in range(40)], dtype=np.int8)
    model = LogisticRegression(max_iter=1000, random_state=42).fit(features, labels)
    with pytest.raises(ExportError, match=f"requires exactly {EXPECTED_OUTPUT_DIMENSION}"):
        export_model(model, "logistic_regression", created_at_utc=FIXED_TIMESTAMP)

    full_features, _ = synthetic_training_data()
    # A single-class Random Forest fits successfully but produces classes_ == [0],
    # so the positive-class contract cannot be satisfied.
    single_class = RandomForestClassifier(
        n_estimators=10, max_depth=3, random_state=42, n_jobs=1
    ).fit(full_features, np.zeros(SYNTHETIC_ROW_COUNT, dtype=np.int8))
    with pytest.raises(ExportError, match=r"classes_ ordered \[0, 1\]"):
        export_model(single_class, "random_forest", created_at_utc=FIXED_TIMESTAMP)


def test_export_rejects_invalid_provenance_arguments(fitted_models):
    model = fitted_models["logistic_regression"]
    with pytest.raises(ExportError, match="training_run_id"):
        export_model(
            model,
            "logistic_regression",
            training_run_id="../escape",
            created_at_utc=FIXED_TIMESTAMP,
        )
    with pytest.raises(ExportError, match="lowercase hexadecimal"):
        export_model(
            model,
            "logistic_regression",
            dataset_sha256="A" * 64,
            created_at_utc=FIXED_TIMESTAMP,
        )
    with pytest.raises(ExportError, match="UTC timestamp"):
        export_model(
            model,
            "logistic_regression",
            created_at_utc="2026-01-01",
        )


def _set_main_opset(proto, version: int) -> None:
    for entry in proto.opset_import:
        if entry.domain == "":
            entry.version = version


def _set_ml_opset(proto, version: int) -> None:
    for entry in proto.opset_import:
        if entry.domain == ML_DOMAIN:
            entry.version = version


def _remove_main_opset(proto) -> None:
    for index, entry in enumerate(proto.opset_import):
        if entry.domain == "":
            del proto.opset_import[index]
            return


def _duplicate_main_opset(proto) -> None:
    entry = proto.opset_import.add()
    entry.domain = ""
    entry.version = ONNX_MAIN_OPSET


def _rename_label_output(proto) -> None:
    proto.graph.output[0].name = "prediction"


def _widen_probability_columns(proto) -> None:
    proto.graph.output[1].type.tensor_type.shape.dim[1].dim_value = 3


def _make_probabilities_a_sequence(proto) -> None:
    value_info_type = proto.graph.output[1].type
    value_info_type.ClearField("tensor_type")
    value_info_type.sequence_type.elem_type.tensor_type.elem_type = onnx.TensorProto.FLOAT


def _narrow_input_width(proto) -> None:
    proto.graph.input[0].type.tensor_type.shape.dim[1].dim_value = 21


def _change_input_dtype(proto) -> None:
    proto.graph.input[0].type.tensor_type.elem_type = onnx.TensorProto.INT64


def _change_label_dtype(proto) -> None:
    proto.graph.output[0].type.tensor_type.elem_type = onnx.TensorProto.FLOAT


def _add_default_domain_operator(proto) -> None:
    node = proto.graph.node.add()
    node.op_type = "Identity"
    node.domain = ""
    node.input.append(INPUT_NAME)
    node.output.append(LABEL_OUTPUT_NAME)


def _add_foreign_domain_operator(proto) -> None:
    node = proto.graph.node.add()
    node.op_type = "CustomOperator"
    node.domain = "com.example.ops"


GRAPH_MUTATIONS = [
    ("ir_version_above_ceiling", lambda p: setattr(p, "ir_version", MAX_ONNX_IR_VERSION + 1), "IR version"),
    ("main_opset_not_21", lambda p: _set_main_opset(p, 20), "main ONNX opset"),
    ("ml_opset_5", lambda p: _set_ml_opset(p, 5), "ai.onnx.ml opset"),
    ("missing_main_opset", _remove_main_opset, "exactly the default and ai.onnx.ml"),
    ("duplicate_main_opset", _duplicate_main_opset, "more than once"),
    ("renamed_output", _rename_label_output, "outputs must be exactly"),
    ("three_probability_columns", _widen_probability_columns, "exactly 2 class columns"),
    ("probabilities_as_sequence", _make_probabilities_a_sequence, "not a sequence or map|must be a tensor"),
    ("input_width_21", _narrow_input_width, "22 columns"),
    ("input_dtype_int64", _change_input_dtype, "must be float32"),
    ("label_dtype_float", _change_label_dtype, "must be an int64 tensor"),
    ("default_domain_operator", _add_default_domain_operator, "preprocessing"),
    ("foreign_domain_operator", _add_foreign_domain_operator, "unsupported operator domain"),
]


@pytest.mark.parametrize("case_name,mutate,message", GRAPH_MUTATIONS, ids=[case[0] for case in GRAPH_MUTATIONS])
def test_validate_onnx_model_rejects_incompatible_graphs(exports, case_name, mutate, message):
    proto = deepcopy(_exported(exports, "logistic_regression").model_proto)
    mutate(proto)
    with pytest.raises(GraphValidationError, match=message):
        validate_onnx_model(proto)


def test_export_models_writes_each_graph_and_a_shared_manifest(fitted_models, tmp_path):
    selected = {
        name: fitted_models[name]
        for name in ("logistic_regression", "random_forest")
    }
    output_dir = tmp_path / "onnx"
    results = export_models(
        selected,
        output_dir=output_dir,
        training_run_id=FIXED_RUN_ID,
        dataset_sha256=DATASET_SHA,
        created_at_utc=FIXED_TIMESTAMP,
    )
    assert set(results) == set(selected)
    assert (output_dir / "logistic_regression.onnx").exists()
    assert (output_dir / "random_forest.onnx").exists()
    assert not (output_dir / "xgboost.onnx").exists()

    manifest = json.loads((output_dir / "onnx_export_manifest.json").read_text("utf-8"))
    assert manifest["export_format_version"] == EXPORT_FORMAT_VERSION
    assert manifest["created_at_utc"] == FIXED_TIMESTAMP
    assert manifest["training_run_id"] == FIXED_RUN_ID
    assert manifest["dataset_sha256"] == DATASET_SHA
    assert manifest["output_feature_order"] == list(OUTPUT_FEATURE_NAMES)
    assert manifest["positive_class"] == POSITIVE_CLASS
    assert manifest["artifact_policy"].startswith("ONNX files are local build artifacts")
    assert "gitignored" in manifest["artifact_policy"]

    for name, result in results.items():
        file_path = output_dir / f"{name}.onnx"
        entry = manifest["models"][name]
        assert entry["file_name"] == f"{name}.onnx"
        assert entry["sha256"] == hashlib.sha256(file_path.read_bytes()).hexdigest() == result.sha256
        assert entry["size_bytes"] == file_path.stat().st_size
        assert entry["main_opset"] == ONNX_MAIN_OPSET

    with pytest.raises(ExportError, match="non-empty mapping"):
        export_models({}, output_dir=output_dir)
    with pytest.raises(UnsupportedModelError, match="unknown model"):
        export_models({"not_a_model": selected["logistic_regression"]}, output_dir=output_dir)


def test_manifest_is_deterministic_for_a_fixed_timestamp(fitted_models, tmp_path):
    selected = {"logistic_regression": fitted_models["logistic_regression"]}
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    for directory in (first_dir, second_dir):
        export_models(
            selected,
            output_dir=directory,
            training_run_id=FIXED_RUN_ID,
            dataset_sha256=DATASET_SHA,
            created_at_utc=FIXED_TIMESTAMP,
        )
    assert (first_dir / "onnx_export_manifest.json").read_bytes() == (
        second_dir / "onnx_export_manifest.json"
    ).read_bytes()
    assert (first_dir / "logistic_regression.onnx").read_bytes() == (
        second_dir / "logistic_regression.onnx"
    ).read_bytes()
