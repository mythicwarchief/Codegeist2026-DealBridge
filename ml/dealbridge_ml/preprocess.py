"""Deterministic feature preprocessing for the DealBridge P4.1 pipeline.

This module is offline/build-time Python only. It takes **only** the exact
``features`` object from a validated ``dealbridge-training-dataset-v1`` row and
turns it into a fixed-order ``float32`` vector suitable for future models.

It deliberately does not accept a full dataset row: ``label``, ``validation``,
``recordId``, dates or any other metadata are not model inputs. The exact
feature contract (keys, types, ranges and within-feature invariants) is enforced
by :func:`dealbridge_ml.schema.validate_features`.

The encoding is deterministic and independent of dataset order. It consists of:

* 11 numeric integer fields converted to ``float32``;
* 2 boolean fields converted to ``0.0`` / ``1.0``;
* ``category`` one-hot encoded against the fixed eight-value enum;
* ``phase1LevelAtCreation`` mapped with a documented ordinal encoding
  (``low=0.0``, ``medium=1.0``, ``high=2.0``, ``critical=3.0``).

Optional numeric standardization is fitted **only** through
:func:`fit_preprocessing_spec` on training rows; :func:`transform_features` and
:func:`transform_feature_rows` never re-fit parameters and are safe for
validation/test rows.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any, Iterable, Mapping

import numpy as np

from .schema import (
    CATEGORY_VALUES,
    FEATURE_NAMES,
    PHASE1_LEVEL_VALUES,
    SchemaValidationError,
    validate_features,
)

# Bump when the canonical feature order, encoding or scaling semantics change.
PREPROCESSING_SPEC_VERSION = "dealbridge-preprocessing-v1"

# One canonical input order: exactly the P4.0 feature contract order.
CANONICAL_FEATURE_ORDER = FEATURE_NAMES

CATEGORY_ORDER = CATEGORY_VALUES
PHASE1_LEVEL_ORDER = PHASE1_LEVEL_VALUES

# Fixed documented ordinal mapping for risk level. The raw numeric score is
# already a separate feature; the ordinal preserves the low -> critical
# ordering without assuming one-hot linear independence.
PHASE1_LEVEL_ENCODING: dict[str, float] = {
    "low": 0.0,
    "medium": 1.0,
    "high": 2.0,
    "critical": 3.0,
}

# Numeric fields that are converted to float32 and, when scaling is enabled,
# standardized. Booleans, one-hots and the ordinal level are not scaled.
NUMERIC_INTEGER_FEATURES = (
    "leadTimeDays",
    "dueWeekday",
    "dueDayOfMonth",
    "titleLength",
    "descriptionLength",
    "descriptionWordCount",
    "acceptanceCriteriaLength",
    "obligationCount",
    "obligationTotalLength",
    "phase1ScoreAtCreation",
    "phase1FactorCountAtCreation",
)

BOOLEAN_FEATURES = (
    "dueIsMonthEnd",
    "hasAcceptanceCriteria",
)

# Canonical output column order: each input feature is expanded in place in the
# P4.0 feature order. ``category`` becomes eight columns and
# ``phase1LevelAtCreation`` becomes one ordinal column.
OUTPUT_FEATURE_NAMES = (
    "leadTimeDays",
    "dueWeekday",
    "dueDayOfMonth",
    "dueIsMonthEnd",
    "category_feature",
    "category_integration",
    "category_customization",
    "category_delivery",
    "category_migration",
    "category_support",
    "category_training",
    "category_other",
    "titleLength",
    "descriptionLength",
    "descriptionWordCount",
    "hasAcceptanceCriteria",
    "acceptanceCriteriaLength",
    "obligationCount",
    "obligationTotalLength",
    "phase1ScoreAtCreation",
    "phase1LevelAtCreation_ordinal",
    "phase1FactorCountAtCreation",
)

# Output column index for each numeric field. Derived from the single canonical
# output order so scaling and encoding cannot drift apart.
NUMERIC_OUTPUT_INDICES = {
    name: OUTPUT_FEATURE_NAMES.index(name) for name in NUMERIC_INTEGER_FEATURES
}

EXPECTED_OUTPUT_DIMENSION = len(OUTPUT_FEATURE_NAMES)


class PreprocessingError(ValueError):
    """Raised when a preprocessing specification is malformed or incompatible."""


@dataclass(frozen=True)
class PreprocessingSpec:
    """Serializable deterministic preprocessing specification.

    The encoding vocabularies are fixed by the P4.0 contract. Optional numeric
    scaling stores one mean and one standard deviation per numeric feature,
    fitted on training rows only. If a numeric column has zero variance its
    stored standard deviation is ``1.0`` so the scaled column becomes ``0.0``.
    """

    spec_version: str = PREPROCESSING_SPEC_VERSION
    feature_order: tuple[str, ...] = CANONICAL_FEATURE_ORDER
    output_feature_order: tuple[str, ...] = OUTPUT_FEATURE_NAMES
    category_order: tuple[str, ...] = CATEGORY_ORDER
    phase1_level_order: tuple[str, ...] = PHASE1_LEVEL_ORDER
    phase1_level_encoding: tuple[tuple[str, float], ...] = tuple(
        PHASE1_LEVEL_ENCODING.items()
    )
    scale_numeric: bool = False
    numeric_means: tuple[float, ...] | None = None
    numeric_stds: tuple[float, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this specification."""
        return {
            "spec_version": self.spec_version,
            "feature_order": list(self.feature_order),
            "output_feature_order": list(self.output_feature_order),
            "category_order": list(self.category_order),
            "phase1_level_order": list(self.phase1_level_order),
            "phase1_level_encoding": dict(self.phase1_level_encoding),
            "scale_numeric": self.scale_numeric,
            "numeric_means": (
                list(self.numeric_means) if self.numeric_means is not None else None
            ),
            "numeric_stds": (
                list(self.numeric_stds) if self.numeric_stds is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, payload: Any) -> "PreprocessingSpec":
        """Parse a specification dictionary and fail closed on unknown shape."""
        if not isinstance(payload, dict):
            raise PreprocessingError("preprocessing specification must be a JSON object.")
        expected_keys = {
            "spec_version",
            "feature_order",
            "output_feature_order",
            "category_order",
            "phase1_level_order",
            "phase1_level_encoding",
            "scale_numeric",
            "numeric_means",
            "numeric_stds",
        }
        actual_keys = set(payload.keys())
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            extra = sorted(actual_keys - expected_keys)
            details = []
            if missing:
                details.append(f"missing key(s): {', '.join(missing)}")
            if extra:
                details.append(f"unexpected key(s): {', '.join(extra)}")
            raise PreprocessingError(
                f"preprocessing specification keys are invalid ({'; '.join(details)})."
            )

        def as_string_tuple(value: Any, field: str) -> tuple[str, ...]:
            if not isinstance(value, (list, tuple)) or not all(
                isinstance(item, str) for item in value
            ):
                raise PreprocessingError(f"preprocessing spec {field} must be a list of strings.")
            return tuple(value)

        encoding = payload["phase1_level_encoding"]
        if not isinstance(encoding, dict) or not all(
            isinstance(key, str)
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            for key, value in encoding.items()
        ):
            raise PreprocessingError(
                "preprocessing spec phase1_level_encoding must be a mapping of strings to numbers."
            )

        def as_float_tuple_or_none(value: Any, field: str) -> tuple[float, ...] | None:
            if value is None:
                return None
            if not isinstance(value, (list, tuple)) or not all(
                isinstance(item, (int, float)) and not isinstance(item, bool)
                for item in value
            ):
                raise PreprocessingError(
                    f"preprocessing spec {field} must be a list of numbers or null."
                )
            return tuple(float(item) for item in value)

        if type(payload["scale_numeric"]) is not bool:
            raise PreprocessingError("preprocessing spec scale_numeric must be a boolean.")

        spec = cls(
            spec_version=payload["spec_version"],
            feature_order=as_string_tuple(payload["feature_order"], "feature_order"),
            output_feature_order=as_string_tuple(
                payload["output_feature_order"], "output_feature_order"
            ),
            category_order=as_string_tuple(payload["category_order"], "category_order"),
            phase1_level_order=as_string_tuple(
                payload["phase1_level_order"], "phase1_level_order"
            ),
            phase1_level_encoding=tuple(
                (level, float(encoding[level])) for level in PHASE1_LEVEL_ORDER
            ),
            scale_numeric=payload["scale_numeric"],
            numeric_means=as_float_tuple_or_none(payload["numeric_means"], "numeric_means"),
            numeric_stds=as_float_tuple_or_none(payload["numeric_stds"], "numeric_stds"),
        )
        return spec


def default_preprocessing_spec() -> PreprocessingSpec:
    """Return the unscaled canonical deterministic preprocessing spec."""
    return PreprocessingSpec()


def _validate_spec(spec: PreprocessingSpec) -> PreprocessingSpec:
    if not isinstance(spec, PreprocessingSpec):
        raise PreprocessingError("spec must be a PreprocessingSpec instance.")
    if spec.spec_version != PREPROCESSING_SPEC_VERSION:
        raise PreprocessingError(
            f"unsupported preprocessing spec_version {spec.spec_version!r}; "
            f"expected {PREPROCESSING_SPEC_VERSION!r}."
        )
    if tuple(spec.feature_order) != CANONICAL_FEATURE_ORDER:
        raise PreprocessingError("preprocessing spec feature_order does not match the P4.0 contract.")
    if tuple(spec.output_feature_order) != OUTPUT_FEATURE_NAMES:
        raise PreprocessingError("preprocessing spec output_feature_order is incompatible.")
    if tuple(spec.category_order) != CATEGORY_ORDER:
        raise PreprocessingError("preprocessing spec category_order is incompatible.")
    if tuple(spec.phase1_level_order) != PHASE1_LEVEL_ORDER:
        raise PreprocessingError("preprocessing spec phase1_level_order is incompatible.")
    if tuple(spec.phase1_level_encoding) != tuple(PHASE1_LEVEL_ENCODING.items()):
        raise PreprocessingError("preprocessing spec phase1_level_encoding is incompatible.")

    if spec.scale_numeric:
        if spec.numeric_means is None or spec.numeric_stds is None:
            raise PreprocessingError(
                "scaled preprocessing spec requires numeric_means and numeric_stds."
            )
        if len(spec.numeric_means) != len(NUMERIC_INTEGER_FEATURES) or len(
            spec.numeric_stds
        ) != len(NUMERIC_INTEGER_FEATURES):
            raise PreprocessingError(
                "numeric scaler parameters must contain one value per numeric feature."
            )
        for mean, std in zip(spec.numeric_means, spec.numeric_stds):
            if not math.isfinite(mean) or not math.isfinite(std):
                raise PreprocessingError("numeric scaler parameters must be finite.")
            if std <= 0.0:
                raise PreprocessingError("numeric scaler standard deviations must be positive.")
    else:
        if spec.numeric_means is not None or spec.numeric_stds is not None:
            raise PreprocessingError(
                "unscaled preprocessing spec must not contain numeric scaler parameters."
            )
    return spec


def serialize_preprocessing_spec(spec: PreprocessingSpec) -> str:
    """Serialize a validated spec to deterministic JSON text."""
    _validate_spec(spec)
    return json.dumps(spec.to_dict(), sort_keys=True, separators=(",", ":"))


def deserialize_preprocessing_spec(payload: str) -> PreprocessingSpec:
    """Parse serialized JSON and validate compatibility before use."""
    if not isinstance(payload, str):
        raise PreprocessingError("serialized preprocessing spec must be a string.")

    def reject_constant(token: str) -> Any:
        raise ValueError(f"non-standard JSON numeric constant {token!r}")

    try:
        decoded = json.loads(payload, parse_constant=reject_constant)
    except (json.JSONDecodeError, ValueError) as error:
        raise PreprocessingError(f"invalid preprocessing spec JSON: {error}") from error
    return _validate_spec(PreprocessingSpec.from_dict(decoded))


def _encode_unscaled(features: Any) -> list[float]:
    # validate_features enforces the exact 15-key feature-only contract; extra
    # keys such as label, validation, recordId or dates are rejected here.
    validate_features(features)

    encoded: list[float] = []
    for feature_name in CANONICAL_FEATURE_ORDER:
        value = features[feature_name]
        if feature_name in NUMERIC_INTEGER_FEATURES:
            encoded.append(float(value))
        elif feature_name in BOOLEAN_FEATURES:
            # validate_features guarantees a real Python bool.
            encoded.append(1.0 if value else 0.0)
        elif feature_name == "category":
            # Fixed enum order; unknown categories are rejected upstream.
            encoded.extend(
                1.0 if value == category else 0.0 for category in CATEGORY_ORDER
            )
        elif feature_name == "phase1LevelAtCreation":
            encoded.append(PHASE1_LEVEL_ENCODING[value])
        else:  # pragma: no cover - canonical order is fixed and exhaustive
            raise PreprocessingError(f"unhandled feature {feature_name!r}.")

    if len(encoded) != EXPECTED_OUTPUT_DIMENSION:  # pragma: no cover - invariant check
        raise PreprocessingError(
            f"encoded feature dimension {len(encoded)} != {EXPECTED_OUTPUT_DIMENSION}."
        )
    return encoded


def transform_features(
    features: Mapping[str, Any],
    spec: PreprocessingSpec | None = None,
) -> np.ndarray:
    """Transform one ``features`` object into a 1-D ``float32`` vector.

    Passing any row metadata (for example ``label``, ``validation`` or
    ``recordId``) is rejected because only the feature object is accepted.
    Transform never fits or updates scaler parameters.
    """
    effective_spec = default_preprocessing_spec() if spec is None else spec
    _validate_spec(effective_spec)

    vector = np.asarray(_encode_unscaled(features), dtype=np.float32)

    if effective_spec.scale_numeric:
        # Do the arithmetic in float64, then convert the final vector to the
        # required float32 model input dtype.
        scaled = vector.astype(np.float64)
        assert effective_spec.numeric_means is not None
        assert effective_spec.numeric_stds is not None
        for index, feature_name in enumerate(NUMERIC_INTEGER_FEATURES):
            output_index = NUMERIC_OUTPUT_INDICES[feature_name]
            scaled[output_index] = (
                scaled[output_index] - effective_spec.numeric_means[index]
            ) / effective_spec.numeric_stds[index]
        vector = scaled.astype(np.float32)

    if not np.all(np.isfinite(vector)):
        raise PreprocessingError("preprocessed feature vector contains non-finite values.")
    return vector


def transform_feature_rows(
    feature_rows: Iterable[Mapping[str, Any]],
    spec: PreprocessingSpec | None = None,
) -> np.ndarray:
    """Transform an ordered iterable of feature objects to an ``(n, 22)`` array.

    Row order is preserved. Each row is transformed independently, so the
    numeric output for a row does not depend on which other rows are present.
    """
    if isinstance(feature_rows, (str, bytes, Mapping)):
        raise PreprocessingError("feature_rows must be an iterable of feature objects.")
    try:
        rows = list(feature_rows)
    except TypeError as error:
        raise PreprocessingError(
            "feature_rows must be an iterable of feature objects."
        ) from error

    effective_spec = default_preprocessing_spec() if spec is None else spec
    _validate_spec(effective_spec)

    if not rows:
        return np.empty((0, EXPECTED_OUTPUT_DIMENSION), dtype=np.float32)

    return np.stack(
        [transform_features(row, effective_spec) for row in rows], axis=0
    ).astype(np.float32, copy=False)


def fit_preprocessing_spec(
    training_feature_rows: Iterable[Mapping[str, Any]],
    *,
    scale_numeric: bool = True,
) -> PreprocessingSpec:
    """Fit preprocessing parameters on **training feature objects only**.

    The encoding vocabularies are fixed contract constants; only the optional
    numeric standardizer is fitted here. Callers must pass training rows only.
    Validation/test rows must be transformed with the returned spec via
    :func:`transform_features` / :func:`transform_feature_rows`.
    """
    if type(scale_numeric) is not bool:
        raise PreprocessingError("scale_numeric must be a boolean.")
    if isinstance(training_feature_rows, (str, bytes, Mapping)):
        raise PreprocessingError(
            "training_feature_rows must be an iterable of feature objects."
        )
    try:
        rows = list(training_feature_rows)
    except TypeError as error:
        raise PreprocessingError(
            "training_feature_rows must be an iterable of feature objects."
        ) from error

    if not rows:
        raise PreprocessingError("cannot fit preprocessing spec on empty training data.")

    base_spec = default_preprocessing_spec()
    # Validate every training row before fitting any statistic.
    raw_matrix = transform_feature_rows(rows, base_spec)

    if not scale_numeric:
        return base_spec

    means: list[float] = []
    stds: list[float] = []
    for feature_name in NUMERIC_INTEGER_FEATURES:
        column = raw_matrix[:, NUMERIC_OUTPUT_INDICES[feature_name]].astype(np.float64)
        mean = float(np.mean(column))
        std = float(np.std(column, ddof=0))
        if not math.isfinite(mean) or not math.isfinite(std):
            raise PreprocessingError(
                f"cannot fit scaler for {feature_name}: non-finite statistic."
            )
        # Constant columns are centered to 0.0 with a unit denominator.
        if std == 0.0:
            std = 1.0
        means.append(mean)
        stds.append(std)

    return PreprocessingSpec(
        scale_numeric=True,
        numeric_means=tuple(means),
        numeric_stds=tuple(stds),
    )


__all__ = [
    "BOOLEAN_FEATURES",
    "CANONICAL_FEATURE_ORDER",
    "CATEGORY_ORDER",
    "EXPECTED_OUTPUT_DIMENSION",
    "NUMERIC_INTEGER_FEATURES",
    "NUMERIC_OUTPUT_INDICES",
    "OUTPUT_FEATURE_NAMES",
    "PHASE1_LEVEL_ENCODING",
    "PHASE1_LEVEL_ORDER",
    "PREPROCESSING_SPEC_VERSION",
    "PreprocessingError",
    "PreprocessingSpec",
    "SchemaValidationError",
    "default_preprocessing_spec",
    "deserialize_preprocessing_spec",
    "fit_preprocessing_spec",
    "serialize_preprocessing_spec",
    "transform_feature_rows",
    "transform_features",
]
