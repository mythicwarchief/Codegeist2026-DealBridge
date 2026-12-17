"""ONNX export layer for the offline DealBridge P4.1d pipeline.

This module is build-time / offline Python only. It turns an already fitted
DealBridge model into a small ONNX graph with one shared contract so the future
Forge inference code can be written once for all three model families:

* input  ``features``      ``tensor(float)``  ``[N, 22]``
* output ``label``         ``tensor(int64)``  ``[N]``
* output ``probabilities`` ``tensor(float)``  ``[N, 2]``

Column 1 of ``probabilities`` is the positive ``isLate`` class, exactly like
``dealbridge_ml.models.predict_late_probabilities``. ``zipmap`` is disabled so
probabilities are a plain tensor rather than a list of maps.

Three important design decisions are worth stating explicitly:

1. **Preprocessing stays outside the graph.** The exported model consumes the
   canonical 22 float32 columns produced by
   :mod:`dealbridge_ml.preprocess`. No scaler, one-hot encoder or other Python
   preprocessing is embedded in, or duplicated by, the ONNX graph. The export
   validates that the graph contains only ``ai.onnx.ml`` operators, which makes
   an accidentally embedded preprocessing step a hard failure.

2. **Opsets are pinned.** The main ONNX domain is always declared as opset
   ``21`` and the ``ai.onnx.ml`` domain must stay within opsets ``1``-``4``.
   ``ai.onnx.ml`` opset 5 changes the tree-ensemble attributes and is therefore
   rejected instead of being silently accepted.

3. **IR version is capped.** The Forge inference runtime is expected to embed a
   specific ONNX release. ``MAX_ONNX_IR_VERSION`` records the highest IR version
   the audited runtime (onnxruntime 1.24.3 embedding ONNX 1.20.1) supports.
   Exports above that ceiling are rejected rather than shipped and debugged in
   production.

Converter quirks handled here, deliberately and visibly:

* ``skl2onnx`` (Logistic Regression, Random Forest) writes the main-domain
  opset entry twice. Duplicate entries are de-duplicated to exactly one entry
  per domain before validation.
* ``onnxmltools`` (XGBoost) currently caps its own target opset at 15 and emits
  a graph that only contains ``ai.onnx.ml`` nodes, so it declares no main-domain
  opset at all. Because no node in the graph depends on main-domain semantics,
  the export adds the required ``"" : 21`` declaration and records that this
  normalization happened in the model metadata. If a future converter emits
  main-domain operators, that shortcut is refused and the converter must be
  asked for opset 21 directly.

Nothing here trains a model, reads a dataset, installs a dependency, writes to
Forge storage or modifies the Forge app. Exported ``.onnx`` files are build
artifacts and must stay under a gitignored directory.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
from typing import Any, Mapping

import numpy as np
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from .models import MODEL_LIBRARIES, MODEL_ORDER
from .preprocess import (
    CANONICAL_FEATURE_ORDER,
    EXPECTED_OUTPUT_DIMENSION,
    OUTPUT_FEATURE_NAMES,
    PREPROCESSING_SPEC_VERSION,
)
from .schema import DATASET_SCHEMA_VERSION

# Bump when the exported graph contract, output names or provenance keys change.
EXPORT_FORMAT_VERSION = "dealbridge-onnx-export-v1"

# Contract constants. These are intentionally module-level so tests and future
# readers can assert against the exact values instead of re-deriving them.
ONNX_MAIN_OPSET = 21
MAX_ONNX_IR_VERSION = 13
MIN_SUPPORTED_ML_OPSET = 1
MAX_SUPPORTED_ML_OPSET = 4
DEFAULT_DOMAIN = ""
ML_DOMAIN = "ai.onnx.ml"
INPUT_NAME = "features"
LABEL_OUTPUT_NAME = "label"
PROBABILITY_OUTPUT_NAME = "probabilities"
POSITIVE_CLASS = "isLate=true"
POSITIVE_CLASS_INDEX = 1
PRODUCER_NAME = "dealbridge-ml"

# XGBoost's onnxmltools converter declares only ai.onnx.ml operators, so the
# main-domain opset can be raised to 21 without changing graph semantics. This
# table documents the exact operator each family is expected to produce.
EXPECTED_ML_OPERATOR: dict[str, str] = {
    "logistic_regression": "LinearClassifier",
    "random_forest": "TreeEnsembleClassifier",
    "xgboost": "TreeEnsembleClassifier",
}

# Run identifiers and dataset fingerprints are copied verbatim from the P4.1c
# provenance. They are validated before being written into model metadata so a
# malformed value cannot masquerade as provenance.
_RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_TIMESTAMP_PATTERN = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")


class ExportError(ValueError):
    """Base class for ONNX export contract errors."""


class ExportDependencyError(ExportError):
    """Raised when an optional export dependency is not installed."""


class UnsupportedModelError(ExportError):
    """Raised when an estimator is not one of the three supported families."""


class GraphValidationError(ExportError):
    """Raised when an exported graph violates the shared ONNX contract."""


@dataclass(frozen=True)
class ExportResult:
    """Outcome of one successful export.

    ``model_proto`` is the final, checker-validated ONNX model. ``onnx_bytes``
    is the exact serialized form that was hashed and (optionally) written to
    disk, so tests and callers can assert that the file matches the bytes that
    were validated.
    """

    model_name: str
    model_proto: Any
    onnx_bytes: bytes
    sha256: str
    size_bytes: int
    summary: dict[str, Any]
    path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary, safe to write to a manifest."""
        payload = deepcopy(self.summary)
        payload["model_type"] = self.model_name
        payload["file_name"] = self.path.name if self.path is not None else None
        payload["sha256"] = self.sha256
        payload["size_bytes"] = self.size_bytes
        return payload


def _require_module(module_name: str, *, purpose: str) -> Any:
    """Import an export dependency or fail with an actionable message.

    Dependencies are never installed automatically. The pinned export stack is
    documented in ``ml/requirements.txt`` and lives in the isolated
    ``ml/.venv-onnx`` environment.
    """
    try:
        return importlib.import_module(module_name)
    except ImportError as error:  # pragma: no cover - environment specific
        raise ExportDependencyError(
            f"ONNX export for {purpose} requires the '{module_name}' package, which "
            "is not installed in this environment. No dependency was installed "
            "automatically; use the pinned offline export environment documented "
            "in ml/requirements.txt."
        ) from error


def _require_onnx() -> Any:
    return _require_module("onnx", purpose="validation")


def _package_version(distribution_name: str) -> str:
    """Return an installed distribution version, or 'unknown' when absent."""
    try:
        return importlib.metadata.version(distribution_name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _utc_timestamp() -> str:
    """Return the current UTC time in the same format used by the manifest."""
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _validate_run_id(run_id: Any) -> str:
    if type(run_id) is not str or _RUN_ID_PATTERN.fullmatch(run_id) is None:
        raise ExportError(
            "training_run_id must contain only letters, digits, '.', '_' or '-' "
            "and must start with a letter or digit."
        )
    return run_id


def _validate_dataset_sha256(dataset_sha256: Any) -> str:
    if type(dataset_sha256) is not str or _SHA256_PATTERN.fullmatch(dataset_sha256) is None:
        raise ExportError(
            "dataset_sha256 must be a 64-character lowercase hexadecimal SHA-256 value."
        )
    return dataset_sha256


def _validate_created_at(value: Any) -> str:
    if type(value) is not str or _TIMESTAMP_PATTERN.fullmatch(value) is None:
        raise ExportError(
            "created_at_utc must be a UTC timestamp formatted as "
            "'YYYY-MM-DDTHH:MM:SSZ'."
        )
    return value


def _expected_estimator_classes(model_name: str) -> tuple[type, ...]:
    """Return the estimator classes accepted for a registered model family."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    if model_name == "logistic_regression":
        return (LogisticRegression,)
    if model_name == "random_forest":
        return (RandomForestClassifier,)

    # XGBoost is imported lazily, mirroring dealbridge_ml.models. Export must
    # never install it implicitly.
    xgboost = _require_module("xgboost", purpose="the XGBoost model")
    xgboost_classifier = getattr(xgboost, "XGBClassifier", None)
    if xgboost_classifier is None:  # pragma: no cover - defensive check
        raise ExportDependencyError(
            "The installed 'xgboost' package does not expose XGBClassifier."
        )
    return (xgboost_classifier,)


def _validate_estimator(model: Any, model_name: str) -> None:
    """Reject unsupported, unfitted or contract-incompatible estimators.

    Checks run before conversion so a clear ``ExportError`` is raised instead of
    a low-level converter traceback.
    """
    if model_name not in MODEL_ORDER:
        raise UnsupportedModelError(
            f"unknown model {model_name!r}; expected one of: {', '.join(MODEL_ORDER)}."
        )

    expected_classes = _expected_estimator_classes(model_name)
    if not isinstance(model, expected_classes):
        raise UnsupportedModelError(
            f"{type(model).__name__} cannot be exported as {model_name!r}; expected "
            f"{MODEL_LIBRARIES[model_name]}. Only the three registered DealBridge "
            "model families are supported."
        )

    try:
        check_is_fitted(model)
    except NotFittedError as error:
        raise ExportError(
            f"the {model_name} model is not fitted; fit it before exporting."
        ) from error

    n_features = getattr(model, "n_features_in_", None)
    if n_features is None:
        raise ExportError(
            f"the fitted {model_name} model does not expose n_features_in_, so the "
            "22-column input contract cannot be verified."
        )
    if int(n_features) != EXPECTED_OUTPUT_DIMENSION:
        raise ExportError(
            f"the {model_name} model was fitted on {int(n_features)} features, but "
            f"the ONNX contract requires exactly {EXPECTED_OUTPUT_DIMENSION} "
            "preprocessed columns."
        )

    classes = getattr(model, "classes_", None)
    if classes is None:
        raise ExportError(
            f"the fitted {model_name} model does not expose classes_; the positive "
            "class cannot be identified."
        )
    class_list = [int(value) for value in np.asarray(classes).ravel()]
    if class_list != [0, 1]:
        raise ExportError(
            f"the {model_name} model must expose classes_ ordered [0, 1] with the "
            f"positive isLate class as class 1; got {class_list}."
        )


def _onnxmltools_main_opset_cap() -> int:
    """Return the highest main-domain opset onnxmltools can currently emit."""
    try:
        from onnxmltools.convert.common.onnx_ex import get_maximum_opset_supported
    except ImportError as error:  # pragma: no cover - pinned version exposes it
        raise ExportDependencyError(
            "the installed 'onnxmltools' package does not expose its supported "
            "opset range; cannot verify the converter contract."
        ) from error
    return int(get_maximum_opset_supported())


def _convert_model(model: Any, model_name: str) -> tuple[Any, int]:
    """Convert one fitted estimator and return ``(proto, requested_main_opset)``.

    Logistic Regression and Random Forest use ``skl2onnx``. XGBoost uses
    ``onnxmltools`` because ``skl2onnx`` has no XGBoost operator mapping.
    """
    if model_name == "xgboost":
        onnxmltools = _require_module("onnxmltools", purpose="the XGBoost model")
        from onnxmltools.convert import convert_xgboost
        from onnxmltools.convert.common.data_types import FloatTensorType

        requested = min(ONNX_MAIN_OPSET, _onnxmltools_main_opset_cap())
        try:
            model_proto = convert_xgboost(
                model,
                initial_types=[
                    (INPUT_NAME, FloatTensorType([None, EXPECTED_OUTPUT_DIMENSION]))
                ],
                target_opset=requested,
            )
        except Exception as error:
            raise ExportError(
                f"{model_name} ONNX conversion failed: {type(error).__name__}: {error}"
            ) from error
        return model_proto, requested

    skl2onnx = _require_module("skl2onnx", purpose=model_name)
    from skl2onnx.common.data_types import FloatTensorType

    supported_opset = int(getattr(skl2onnx, "__max_supported_opset__", 0))
    if supported_opset < ONNX_MAIN_OPSET:  # pragma: no cover - pinned version is newer
        raise ExportDependencyError(
            f"skl2onnx {_package_version('skl2onnx')} supports opset "
            f"{supported_opset}, but the export contract requires opset "
            f"{ONNX_MAIN_OPSET}."
        )

    try:
        model_proto = skl2onnx.to_onnx(
            model,
            initial_types=[
                (INPUT_NAME, FloatTensorType([None, EXPECTED_OUTPUT_DIMENSION]))
            ],
            # zipmap=False keeps probabilities as tensor(float)[N, 2] instead of
            # the default list-of-maps representation.
            options={id(model): {"zipmap": False}},
            target_opset=ONNX_MAIN_OPSET,
        )
    except Exception as error:
        raise ExportError(
            f"{model_name} ONNX conversion failed: {type(error).__name__}: {error}"
        ) from error
    return model_proto, ONNX_MAIN_OPSET


def _normalize_opset_imports(
    model_proto: Any,
    *,
    requested_main_opset: int,
) -> dict[str, Any]:
    """De-duplicate opset entries and apply the main-opset contract.

    Returns a small dictionary describing what was done so the decision is
    recorded in provenance rather than happening invisibly.
    """
    versions: dict[str, int] = {}
    for entry in model_proto.opset_import:
        domain = entry.domain
        if domain not in (DEFAULT_DOMAIN, ML_DOMAIN):
            raise GraphValidationError(
                f"exported graph imports unsupported operator domain {domain!r}; "
                f"only {DEFAULT_DOMAIN!r} (default ONNX) and {ML_DOMAIN!r} are allowed."
            )
        versions[domain] = max(versions.get(domain, 0), int(entry.version))

    if ML_DOMAIN not in versions:
        raise GraphValidationError(
            "exported graph does not import the ai.onnx.ml operator domain."
        )
    ml_opset = versions[ML_DOMAIN]
    if not MIN_SUPPORTED_ML_OPSET <= ml_opset <= MAX_SUPPORTED_ML_OPSET:
        raise GraphValidationError(
            f"exported graph uses ai.onnx.ml opset {ml_opset}; supported range is "
            f"{MIN_SUPPORTED_ML_OPSET}-{MAX_SUPPORTED_ML_OPSET} (opset 5 uses "
            "incompatible tree-ensemble attributes)."
        )

    default_domain_nodes = [
        node for node in model_proto.graph.node if node.domain == DEFAULT_DOMAIN
    ]
    declared_main = versions.get(DEFAULT_DOMAIN)

    if default_domain_nodes:
        # Main-domain operators must have been generated with main-opset 21
        # semantics; raising the declaration afterwards would be a lie.
        if requested_main_opset != ONNX_MAIN_OPSET or declared_main != ONNX_MAIN_OPSET:
            raise GraphValidationError(
                "exported graph contains default-domain operators but was not "
                f"converted with main opset {ONNX_MAIN_OPSET} (requested "
                f"{requested_main_opset}, declared {declared_main})."
            )
        normalized = False
    else:
        # No node depends on main-domain semantics (the XGBoost/onnxmltools
        # case), so the missing/high declaration is purely declarative.
        if declared_main not in (None, ONNX_MAIN_OPSET):
            raise GraphValidationError(
                f"exported graph declares main opset {declared_main} without any "
                f"default-domain operators; expected {ONNX_MAIN_OPSET}."
            )
        normalized = declared_main != ONNX_MAIN_OPSET
        versions[DEFAULT_DOMAIN] = ONNX_MAIN_OPSET

    # Rebuild the repeated field from scratch: exactly one entry per domain,
    # sorted for deterministic serialization.
    del model_proto.opset_import[:]
    for domain in sorted(versions):
        entry = model_proto.opset_import.add()
        entry.domain = domain
        entry.version = versions[domain]

    return {
        "main_opset": ONNX_MAIN_OPSET,
        "ml_opset": ml_opset,
        "requested_main_opset": requested_main_opset,
        "main_opset_normalized": normalized,
    }


def _extract_metadata(model_proto: Any) -> dict[str, str]:
    return {prop.key: prop.value for prop in model_proto.metadata_props}


def _apply_provenance(
    model_proto: Any,
    *,
    model: Any,
    model_name: str,
    opset_info: Mapping[str, Any],
    training_run_id: str | None,
    dataset_sha256: str | None,
    created_at_utc: str,
) -> None:
    """Write graph-level and metadata-level provenance.

    ONNX ``metadata_props`` is the portable, runtime-readable provenance slot
    available in every model file, so no sidecar file is required for the graph
    to describe itself.
    """
    existing_keys = {prop.key for prop in model_proto.metadata_props}
    collisions = sorted(key for key in existing_keys if key.startswith("dealbridge."))
    if collisions:  # pragma: no cover - defensive check
        raise ExportError(
            "converter emitted reserved dealbridge metadata key(s): "
            f"{', '.join(collisions)}."
        )

    model_proto.producer_name = PRODUCER_NAME
    model_proto.producer_version = EXPORT_FORMAT_VERSION
    model_proto.graph.name = f"dealbridge_{model_name}"
    model_proto.doc_string = (
        f"DealBridge {model_name} classifier exported for offline inference. "
        f"Input: {INPUT_NAME} float32 [N, {EXPECTED_OUTPUT_DIMENSION}] of canonical "
        "preprocessed features (preprocessing is external). Outputs: label int64 "
        "[N] and probabilities float32 [N, 2]."
    )

    random_state = None
    get_params = getattr(model, "get_params", None)
    if callable(get_params):
        random_state = get_params(deep=False).get("random_state")
    estimator_class = f"{type(model).__module__}.{type(model).__qualname__}"

    entries: list[tuple[str, str]] = [
        ("dealbridge.export_format_version", EXPORT_FORMAT_VERSION),
        ("dealbridge.created_at_utc", created_at_utc),
        ("dealbridge.model_type", model_name),
        ("dealbridge.model_library", MODEL_LIBRARIES[model_name]),
        ("dealbridge.estimator_class", estimator_class),
        ("dealbridge.dataset_schema_version", DATASET_SCHEMA_VERSION),
        ("dealbridge.preprocessing_spec_version", PREPROCESSING_SPEC_VERSION),
        (
            "dealbridge.preprocessing_location",
            "external: preprocessing runs before the graph and is never embedded "
            "or duplicated in it",
        ),
        (
            "dealbridge.input_feature_order",
            json.dumps(list(CANONICAL_FEATURE_ORDER), separators=(",", ":")),
        ),
        (
            "dealbridge.output_feature_order",
            json.dumps(list(OUTPUT_FEATURE_NAMES), separators=(",", ":")),
        ),
        ("dealbridge.input_feature_count", "22"),
        ("dealbridge.output_feature_dimension", str(EXPECTED_OUTPUT_DIMENSION)),
        ("dealbridge.input_name", INPUT_NAME),
        ("dealbridge.input_dtype", "float32"),
        ("dealbridge.output_names", json.dumps([LABEL_OUTPUT_NAME, PROBABILITY_OUTPUT_NAME])),
        ("dealbridge.label_output", LABEL_OUTPUT_NAME),
        ("dealbridge.probability_output", PROBABILITY_OUTPUT_NAME),
        ("dealbridge.positive_class", POSITIVE_CLASS),
        ("dealbridge.positive_class_index", str(POSITIVE_CLASS_INDEX)),
        (
            "dealbridge.probabilities_semantics",
            "float32 [N, 2]; column 0 = class 0 (on time), column 1 = class 1 (isLate)",
        ),
        ("dealbridge.main_opset", str(opset_info["main_opset"])),
        ("dealbridge.ml_opset", str(opset_info["ml_opset"])),
        ("dealbridge.ir_version", str(int(model_proto.ir_version))),
        (
            "dealbridge.converter_main_opset_requested",
            str(opset_info["requested_main_opset"]),
        ),
        (
            "dealbridge.converter_main_opset_normalized",
            "true" if opset_info["main_opset_normalized"] else "false",
        ),
        ("dealbridge.python_version", platform.python_version()),
        ("dealbridge.numpy_version", _package_version("numpy")),
        ("dealbridge.scikit_learn_version", _package_version("scikit-learn")),
        ("dealbridge.onnx_version", _package_version("onnx")),
        ("dealbridge.skl2onnx_version", _package_version("skl2onnx")),
        ("dealbridge.xgboost_version", _package_version("xgboost")),
        ("dealbridge.onnxmltools_version", _package_version("onnxmltools")),
        ("dealbridge.onnxruntime_version", _package_version("onnxruntime")),
    ]
    if training_run_id is not None:
        entries.append(("dealbridge.training_run_id", training_run_id))
    if dataset_sha256 is not None:
        entries.append(("dealbridge.dataset_sha256", dataset_sha256))
    if random_state is not None:
        entries.append(("dealbridge.random_state", str(random_state)))

    for key, value in entries:
        prop = model_proto.metadata_props.add()
        prop.key = key
        prop.value = value


def _elem_type_name(onnx: Any, elem_type: int) -> str:
    """Return a readable tensor element type such as 'float' or 'int64'."""
    try:
        return onnx.TensorProto.DataType.Name(elem_type).lower()
    except ValueError:  # pragma: no cover - defensive check
        return f"unknown({elem_type})"


def _shape_dims(value_info: Any) -> tuple[Any, ...] | None:
    """Return tensor dimensions, using ``None`` for an unspecified dimension."""
    tensor_type = value_info.type.tensor_type
    if not tensor_type.HasField("shape"):
        return None
    dimensions: list[Any] = []
    for dimension in tensor_type.shape.dim:
        if dimension.HasField("dim_value"):
            dimensions.append(int(dimension.dim_value))
        elif dimension.HasField("dim_param"):
            dimensions.append(dimension.dim_param)
        else:
            dimensions.append(None)
    return tuple(dimensions)


def _describe_value_info(onnx: Any, value_info: Any) -> dict[str, Any]:
    tensor_type = value_info.type.tensor_type
    dimensions = _shape_dims(value_info)
    return {
        "name": value_info.name,
        "elem_type": _elem_type_name(onnx, tensor_type.elem_type),
        "shape": list(dimensions) if dimensions is not None else None,
    }


def _require_dynamic_first_dimension(dimensions: tuple[Any, ...], label: str) -> None:
    first = dimensions[0]
    if isinstance(first, int):
        raise GraphValidationError(
            f"{label} must keep a dynamic batch dimension, but its first dimension "
            f"is fixed at {first}."
        )


def _validate_graph_structure(model_proto: Any, onnx: Any) -> None:
    """Enforce IR, opset, input, output and operator-domain contract."""
    if not 1 <= int(model_proto.ir_version) <= MAX_ONNX_IR_VERSION:
        raise GraphValidationError(
            f"exported graph uses ONNX IR version {int(model_proto.ir_version)}; "
            f"the supported ceiling is {MAX_ONNX_IR_VERSION} (ONNX 1.20.1)."
        )

    # Exactly one opset entry per domain, and only the two supported domains.
    versions: dict[str, int] = {}
    for entry in model_proto.opset_import:
        domain = entry.domain
        if domain in versions:
            raise GraphValidationError(
                f"exported graph declares opset domain {domain!r} more than once."
            )
        versions[domain] = int(entry.version)
    if set(versions) != {DEFAULT_DOMAIN, ML_DOMAIN}:
        raise GraphValidationError(
            f"exported graph must declare exactly the default and ai.onnx.ml opset "
            f"domains; got {sorted(versions)}."
        )
    if versions[DEFAULT_DOMAIN] != ONNX_MAIN_OPSET:
        raise GraphValidationError(
            f"exported graph declares main ONNX opset {versions[DEFAULT_DOMAIN]}; "
            f"the contract requires opset {ONNX_MAIN_OPSET}."
        )
    if not MIN_SUPPORTED_ML_OPSET <= versions[ML_DOMAIN] <= MAX_SUPPORTED_ML_OPSET:
        raise GraphValidationError(
            f"exported graph uses ai.onnx.ml opset {versions[ML_DOMAIN]}; supported "
            f"range is {MIN_SUPPORTED_ML_OPSET}-{MAX_SUPPORTED_ML_OPSET}."
        )

    graph = model_proto.graph
    inputs = list(graph.input)
    if len(inputs) != 1 or inputs[0].name != INPUT_NAME:
        raise GraphValidationError(
            f"exported graph must have exactly one input named {INPUT_NAME!r}; got "
            f"{[value_info.name for value_info in inputs]}."
        )
    input_info = inputs[0]
    if not input_info.type.HasField("tensor_type"):
        raise GraphValidationError(
            "exported graph input must be a tensor, not a sequence or map."
        )
    if input_info.type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
        raise GraphValidationError(
            "exported graph input must be float32, got "
            f"{_elem_type_name(onnx, input_info.type.tensor_type.elem_type)}."
        )
    input_dims = _shape_dims(input_info)
    if input_dims is None or len(input_dims) != 2:
        raise GraphValidationError(
            f"exported graph input must be rank 2 ([N, {EXPECTED_OUTPUT_DIMENSION}]); "
            f"got shape {input_dims}."
        )
    _require_dynamic_first_dimension(input_dims, "exported graph input")
    if input_dims[1] != EXPECTED_OUTPUT_DIMENSION:
        raise GraphValidationError(
            f"exported graph input must have {EXPECTED_OUTPUT_DIMENSION} columns; "
            f"got {input_dims[1]!r}."
        )

    outputs = list(graph.output)
    output_names = [value_info.name for value_info in outputs]
    if output_names != [LABEL_OUTPUT_NAME, PROBABILITY_OUTPUT_NAME]:
        raise GraphValidationError(
            f"exported graph outputs must be exactly ['{LABEL_OUTPUT_NAME}', "
            f"'{PROBABILITY_OUTPUT_NAME}']; got {output_names}."
        )

    label_info, probability_info = outputs
    if not label_info.type.HasField("tensor_type") or (
        label_info.type.tensor_type.elem_type != onnx.TensorProto.INT64
    ):
        raise GraphValidationError(
            f"output {LABEL_OUTPUT_NAME!r} must be an int64 tensor."
        )
    label_dims = _shape_dims(label_info)
    if label_dims is None or len(label_dims) != 1:
        raise GraphValidationError(
            f"output {LABEL_OUTPUT_NAME!r} must be rank 1 ([N]); got shape "
            f"{label_dims}."
        )
    _require_dynamic_first_dimension(label_dims, f"output {LABEL_OUTPUT_NAME!r}")

    if not probability_info.type.HasField("tensor_type"):
        raise GraphValidationError(
            f"output {PROBABILITY_OUTPUT_NAME!r} must be a tensor; map/sequence "
            "outputs are not allowed (zipmap must be disabled)."
        )
    if probability_info.type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
        raise GraphValidationError(
            f"output {PROBABILITY_OUTPUT_NAME!r} must be float32, got "
            f"{_elem_type_name(onnx, probability_info.type.tensor_type.elem_type)}."
        )
    probability_dims = _shape_dims(probability_info)
    if probability_dims is None or len(probability_dims) != 2:
        raise GraphValidationError(
            f"output {PROBABILITY_OUTPUT_NAME!r} must be rank 2 ([N, 2]); got shape "
            f"{probability_dims}."
        )
    _require_dynamic_first_dimension(
        probability_dims, f"output {PROBABILITY_OUTPUT_NAME!r}"
    )
    if probability_dims[1] != 2:
        raise GraphValidationError(
            f"output {PROBABILITY_OUTPUT_NAME!r} must have exactly 2 class columns; "
            f"got {probability_dims[1]!r}."
        )

    nodes = list(graph.node)
    if not nodes:
        raise GraphValidationError("exported graph contains no operators.")
    foreign_domains = sorted(
        {node.domain for node in nodes if node.domain not in (DEFAULT_DOMAIN, ML_DOMAIN)}
    )
    if foreign_domains:
        raise GraphValidationError(
            f"exported graph uses unsupported operator domain(s): {foreign_domains}."
        )
    default_domain_operators = sorted(
        node.op_type for node in nodes if node.domain == DEFAULT_DOMAIN
    )
    if default_domain_operators:
        raise GraphValidationError(
            "exported graph contains default-domain operator(s) "
            f"{default_domain_operators}; preprocessing and feature engineering must "
            "stay external to the model graph."
        )
    ml_operators = sorted({node.op_type for node in nodes if node.domain == ML_DOMAIN})
    expected = EXPECTED_ML_OPERATOR.get(_extract_metadata(model_proto).get("dealbridge.model_type"))
    if expected is not None:
        unexpected = [operator for operator in ml_operators if operator != expected]
        if unexpected:
            raise GraphValidationError(
                f"exported graph contains unexpected ai.onnx.ml operator(s) "
                f"{unexpected}; expected only {expected!r}."
            )
        if expected not in ml_operators:
            raise GraphValidationError(
                f"exported graph is missing the expected ai.onnx.ml operator "
                f"{expected!r}; got {ml_operators}."
            )


def summarize_onnx_model(model_proto: Any) -> dict[str, Any]:
    """Return a JSON-serializable description of an exported graph."""
    onnx = _require_onnx()
    opsets = [
        {"domain": entry.domain, "version": int(entry.version)}
        for entry in model_proto.opset_import
    ]
    version_by_domain = {entry["domain"]: entry["version"] for entry in opsets}
    nodes = list(model_proto.graph.node)
    return {
        "ir_version": int(model_proto.ir_version),
        "opsets": opsets,
        "main_opset": version_by_domain.get(DEFAULT_DOMAIN),
        "ml_opset": version_by_domain.get(ML_DOMAIN),
        "producer_name": model_proto.producer_name,
        "producer_version": model_proto.producer_version,
        "graph_name": model_proto.graph.name,
        "inputs": [
            _describe_value_info(onnx, value_info)
            for value_info in model_proto.graph.input
        ],
        "outputs": [
            _describe_value_info(onnx, value_info)
            for value_info in model_proto.graph.output
        ],
        "node_count": len(nodes),
        "ml_operators": sorted(
            {node.op_type for node in nodes if node.domain == ML_DOMAIN}
        ),
        "default_domain_operator_count": sum(
            1 for node in nodes if node.domain == DEFAULT_DOMAIN
        ),
        "metadata": _extract_metadata(model_proto),
    }


def validate_onnx_model(model_proto: Any) -> dict[str, Any]:
    """Validate a graph against the shared contract and return its summary.

    Validation order is deliberate: contract checks first (clear messages),
    then ONNX shape inference and the ONNX checker (full check). Raises
    :class:`GraphValidationError` on any violation.
    """
    onnx = _require_onnx()
    _validate_graph_structure(model_proto, onnx)

    try:
        onnx.shape_inference.infer_shapes(model_proto, strict_mode=True)
    except Exception as error:
        raise GraphValidationError(
            f"ONNX shape inference failed: {type(error).__name__}: {error}"
        ) from error

    try:
        onnx.checker.check_model(model_proto, full_check=True)
    except Exception as error:
        raise GraphValidationError(
            f"ONNX checker rejected the exported graph: {type(error).__name__}: {error}"
        ) from error

    return summarize_onnx_model(model_proto)


def export_model(
    model: Any,
    model_name: str,
    *,
    training_run_id: str | None = None,
    dataset_sha256: str | None = None,
    created_at_utc: str | None = None,
    output_path: str | Path | None = None,
) -> ExportResult:
    """Export one fitted DealBridge model to a validated ONNX graph.

    Parameters are deliberately explicit: provenance is copied in by the
    caller from the P4.1c run manifest rather than being guessed here. An
    optional ``output_path`` writes the exact validated bytes to disk; the
    export layer never creates ``ml/runs/`` implicitly.
    """
    if model_name not in MODEL_ORDER:
        raise UnsupportedModelError(
            f"unknown model {model_name!r}; expected one of: {', '.join(MODEL_ORDER)}."
        )

    validated_run_id = (
        _validate_run_id(training_run_id) if training_run_id is not None else None
    )
    validated_dataset_sha256 = (
        _validate_dataset_sha256(dataset_sha256) if dataset_sha256 is not None else None
    )
    timestamp = (
        _validate_created_at(created_at_utc)
        if created_at_utc is not None
        else _utc_timestamp()
    )

    _validate_estimator(model, model_name)

    model_proto, requested_main_opset = _convert_model(model, model_name)
    opset_info = _normalize_opset_imports(
        model_proto, requested_main_opset=requested_main_opset
    )
    _apply_provenance(
        model_proto,
        model=model,
        model_name=model_name,
        opset_info=opset_info,
        training_run_id=validated_run_id,
        dataset_sha256=validated_dataset_sha256,
        created_at_utc=timestamp,
    )

    summary = validate_onnx_model(model_proto)
    onnx_bytes = model_proto.SerializeToString()
    digest = hashlib.sha256(onnx_bytes).hexdigest()

    path: Path | None = None
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(onnx_bytes)

    summary = {**summary, "sha256": digest, "size_bytes": len(onnx_bytes)}
    return ExportResult(
        model_name=model_name,
        model_proto=model_proto,
        onnx_bytes=onnx_bytes,
        sha256=digest,
        size_bytes=len(onnx_bytes),
        summary=summary,
        path=path,
    )


def export_models(
    models: Mapping[str, Any],
    *,
    output_dir: str | Path,
    training_run_id: str | None = None,
    dataset_sha256: str | None = None,
    created_at_utc: str | None = None,
) -> dict[str, ExportResult]:
    """Export several fitted models into one directory plus a manifest.

    ``<model>.onnx`` is written for each supplied model and
    ``onnx_export_manifest.json`` records the shared feature contract, the run
    provenance and one graph summary per model. The manifest is JSON text with
    sorted keys so it is diff-friendly and deterministic for a fixed timestamp.
    """
    if not isinstance(models, Mapping) or not models:
        raise ExportError("models must be a non-empty mapping of model name to fitted model.")
    unknown = [name for name in models if name not in MODEL_ORDER]
    if unknown:
        raise UnsupportedModelError(
            f"unknown model(s) {sorted(unknown)}; expected any of: {', '.join(MODEL_ORDER)}."
        )

    validated_run_id = (
        _validate_run_id(training_run_id) if training_run_id is not None else None
    )
    validated_dataset_sha256 = (
        _validate_dataset_sha256(dataset_sha256) if dataset_sha256 is not None else None
    )
    timestamp = (
        _validate_created_at(created_at_utc)
        if created_at_utc is not None
        else _utc_timestamp()
    )

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    results: dict[str, ExportResult] = {}
    for model_name in MODEL_ORDER:
        if model_name not in models:
            continue
        results[model_name] = export_model(
            models[model_name],
            model_name,
            training_run_id=validated_run_id,
            dataset_sha256=validated_dataset_sha256,
            created_at_utc=timestamp,
            output_path=directory / f"{model_name}.onnx",
        )

    manifest: dict[str, Any] = {
        "export_format_version": EXPORT_FORMAT_VERSION,
        "created_at_utc": timestamp,
        "python_version": platform.python_version(),
        "dataset_schema_version": DATASET_SCHEMA_VERSION,
        "preprocessing_spec_version": PREPROCESSING_SPEC_VERSION,
        "preprocessing_policy": (
            "preprocessing is external; the ONNX graphs consume the canonical 22 "
            "float32 columns and contain no preprocessing operators"
        ),
        "input_feature_order": list(CANONICAL_FEATURE_ORDER),
        "output_feature_order": list(OUTPUT_FEATURE_NAMES),
        "output_feature_dimension": EXPECTED_OUTPUT_DIMENSION,
        "positive_class": POSITIVE_CLASS,
        "training_run_id": validated_run_id,
        "dataset_sha256": validated_dataset_sha256,
        "models": {
            model_name: result.to_dict() for model_name, result in results.items()
        },
        "artifact_policy": (
            "ONNX files are local build artifacts under a gitignored directory; "
            "they are never committed or bundled into the Forge app by this layer."
        ),
    }
    (directory / "onnx_export_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return results


__all__ = [
    "DEFAULT_DOMAIN",
    "EXPECTED_ML_OPERATOR",
    "EXPORT_FORMAT_VERSION",
    "ExportDependencyError",
    "ExportError",
    "ExportResult",
    "GraphValidationError",
    "INPUT_NAME",
    "LABEL_OUTPUT_NAME",
    "MAX_ONNX_IR_VERSION",
    "MAX_SUPPORTED_ML_OPSET",
    "MIN_SUPPORTED_ML_OPSET",
    "ML_DOMAIN",
    "ONNX_MAIN_OPSET",
    "POSITIVE_CLASS",
    "POSITIVE_CLASS_INDEX",
    "PROBABILITY_OUTPUT_NAME",
    "UnsupportedModelError",
    "export_model",
    "export_models",
    "summarize_onnx_model",
    "validate_onnx_model",
]
