"""Deterministic preprocessing tests for P4.1b.

All feature values come from the explicitly synthetic validator fixture or
copies of it. Nothing here is training data for a deliverable model.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from dealbridge_ml.preprocess import (  # noqa: E402
    BOOLEAN_FEATURES,
    CANONICAL_FEATURE_ORDER,
    CATEGORY_ORDER,
    EXPECTED_OUTPUT_DIMENSION,
    NUMERIC_INTEGER_FEATURES,
    NUMERIC_OUTPUT_INDICES,
    OUTPUT_FEATURE_NAMES,
    PHASE1_LEVEL_ENCODING,
    PHASE1_LEVEL_ORDER,
    PREPROCESSING_SPEC_VERSION,
    PreprocessingError,
    PreprocessingSpec,
    default_preprocessing_spec,
    deserialize_preprocessing_spec,
    fit_preprocessing_spec,
    serialize_preprocessing_spec,
    transform_feature_rows,
    transform_features,
)
from dealbridge_ml.schema import (  # noqa: E402
    FEATURE_NAMES,
    SchemaValidationError,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "valid_synthetic_dataset.jsonl"


def fixture_rows():
    return [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines()]


def fixture_features():
    return copy.deepcopy(fixture_rows()[0]["features"])


def test_canonical_contract_and_output_dimension_are_exact():
    assert CANONICAL_FEATURE_ORDER == FEATURE_NAMES
    assert len(CANONICAL_FEATURE_ORDER) == 15
    assert CATEGORY_ORDER == (
        "feature",
        "integration",
        "customization",
        "delivery",
        "migration",
        "support",
        "training",
        "other",
    )
    assert PHASE1_LEVEL_ORDER == ("low", "medium", "high", "critical")
    assert PHASE1_LEVEL_ENCODING == {
        "low": 0.0,
        "medium": 1.0,
        "high": 2.0,
        "critical": 3.0,
    }
    assert len(NUMERIC_INTEGER_FEATURES) == 11
    assert len(BOOLEAN_FEATURES) == 2
    assert EXPECTED_OUTPUT_DIMENSION == 22
    assert len(OUTPUT_FEATURE_NAMES) == len(set(OUTPUT_FEATURE_NAMES)) == 22
    assert OUTPUT_FEATURE_NAMES == (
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
    for name in NUMERIC_INTEGER_FEATURES:
        assert NUMERIC_OUTPUT_INDICES[name] == OUTPUT_FEATURE_NAMES.index(name)


def test_transform_features_outputs_deterministic_float32_vector_with_exact_ordering():
    features = fixture_features()
    # Row 0 of the synthetic fixture: category=integration, low risk, etc.
    expected = [
        31.0,  # leadTimeDays
        4.0,  # dueWeekday
        5.0,  # dueDayOfMonth
        0.0,  # dueIsMonthEnd (False)
        0.0,  # category_feature
        1.0,  # category_integration
        0.0,  # category_customization
        0.0,  # category_delivery
        0.0,  # category_migration
        0.0,  # category_support
        0.0,  # category_training
        0.0,  # category_other
        34.0,  # titleLength
        81.0,  # descriptionLength
        13.0,  # descriptionWordCount
        1.0,  # hasAcceptanceCriteria (True)
        78.0,  # acceptanceCriteriaLength
        1.0,  # obligationCount
        49.0,  # obligationTotalLength
        23.0,  # phase1ScoreAtCreation
        0.0,  # phase1LevelAtCreation -> low
        2.0,  # phase1FactorCountAtCreation
    ]
    vector = transform_features(features)
    assert isinstance(vector, np.ndarray)
    assert vector.shape == (22,)
    assert vector.dtype == np.float32
    assert vector.tolist() == expected
    # Repeated invocation is identical.
    assert np.array_equal(vector, transform_features(copy.deepcopy(features)))


def test_transform_is_independent_of_dict_key_order_and_dataset_row_order():
    rows = fixture_rows()
    features = fixture_features()
    shuffled = dict(reversed(list(features.items())))
    assert np.array_equal(
        transform_features(features), transform_features(shuffled)
    )

    original = transform_feature_rows([row["features"] for row in rows])
    reversed_input = transform_feature_rows(
        [row["features"] for row in reversed(rows)]
    )
    assert original.shape == (5, EXPECTED_OUTPUT_DIMENSION)
    assert original.dtype == np.float32
    assert np.array_equal(original, reversed_input[::-1])
    for row, expected_row in zip(rows, original):
        assert np.array_equal(transform_features(row["features"]), expected_row)


def test_transform_feature_rows_accepts_empty_iterable_with_fixed_width():
    transformed = transform_feature_rows([])
    assert transformed.shape == (0, EXPECTED_OUTPUT_DIMENSION)
    assert transformed.dtype == np.float32


@pytest.mark.parametrize("category", CATEGORY_ORDER)
def test_every_category_gets_exactly_one_one_hot_column(category):
    features = fixture_features()
    features["category"] = category
    vector = transform_features(features)
    first = OUTPUT_FEATURE_NAMES.index("category_feature")
    last = OUTPUT_FEATURE_NAMES.index("category_other")
    one_hot = vector[first : last + 1].tolist()
    expected = [1.0 if value == category else 0.0 for value in CATEGORY_ORDER]
    assert one_hot == expected


@pytest.mark.parametrize(
    ("score", "level", "expected_encoding"),
    [
        (0, "low", 0.0),
        (24, "low", 0.0),
        (25, "medium", 1.0),
        (49, "medium", 1.0),
        (50, "high", 2.0),
        (74, "high", 2.0),
        (75, "critical", 3.0),
        (100, "critical", 3.0),
    ],
)
def test_phase1_level_uses_documented_fixed_ordinal_mapping(score, level, expected_encoding):
    features = fixture_features()
    features["phase1ScoreAtCreation"] = score
    features["phase1LevelAtCreation"] = level
    vector = transform_features(features)
    assert vector[OUTPUT_FEATURE_NAMES.index("phase1LevelAtCreation_ordinal")] == expected_encoding
    assert vector[OUTPUT_FEATURE_NAMES.index("phase1ScoreAtCreation")] == float(score)


@pytest.mark.parametrize("category", ["unknown", "Feature", "payment", "", None, 1])
def test_unknown_or_invalid_category_is_rejected_deterministically(category):
    features = fixture_features()
    features["category"] = category
    with pytest.raises(SchemaValidationError, match="category"):
        transform_features(features)


@pytest.mark.parametrize(
    "metadata_key",
    ["label", "validation", "recordId", "schemaVersion", "createdAtDate", "status", "embeddings"],
)
def test_row_metadata_and_label_fields_are_never_accepted_as_feature_inputs(metadata_key):
    features = fixture_features()
    features[metadata_key] = {"unexpected": True}
    with pytest.raises(SchemaValidationError, match=metadata_key):
        transform_features(features)


def test_full_record_is_rejected_and_only_features_object_is_accepted():
    row = fixture_rows()[0]
    with pytest.raises(SchemaValidationError, match="unexpected key"):
        transform_features(row)
    # Passing the extracted features object remains valid.
    assert transform_features(row["features"]).shape == (EXPECTED_OUTPUT_DIMENSION,)


def test_missing_or_invalid_feature_values_are_rejected():
    features = fixture_features()
    del features["titleLength"]
    with pytest.raises(SchemaValidationError, match="titleLength"):
        transform_features(features)

    features = fixture_features()
    features["titleLength"] = True  # booleans are not integers
    with pytest.raises(SchemaValidationError, match="titleLength"):
        transform_features(features)

    features = fixture_features()
    features["titleLength"] = -1
    with pytest.raises(SchemaValidationError, match="titleLength"):
        transform_features(features)

    features = fixture_features()
    features["dueWeekday"] = 7
    with pytest.raises(SchemaValidationError, match="dueWeekday"):
        transform_features(features)

    features = fixture_features()
    features["phase1LevelAtCreation"] = "medium"  # inconsistent with score 23
    with pytest.raises(SchemaValidationError, match="phase1LevelAtCreation"):
        transform_features(features)

    features = fixture_features()
    features["hasAcceptanceCriteria"] = False
    with pytest.raises(SchemaValidationError, match="hasAcceptanceCriteria"):
        transform_features(features)


def test_preprocessing_spec_default_is_serializable_and_round_trips():
    spec = default_preprocessing_spec()
    assert isinstance(spec, PreprocessingSpec)
    assert spec.spec_version == PREPROCESSING_SPEC_VERSION
    assert spec.scale_numeric is False
    assert spec.numeric_means is None
    assert spec.numeric_stds is None

    serialized = serialize_preprocessing_spec(spec)
    assert serialized == serialize_preprocessing_spec(default_preprocessing_spec())
    payload = json.loads(serialized)
    assert payload["spec_version"] == PREPROCESSING_SPEC_VERSION
    assert payload["output_feature_order"] == list(OUTPUT_FEATURE_NAMES)
    assert payload["category_order"] == list(CATEGORY_ORDER)
    assert payload["phase1_level_encoding"] == PHASE1_LEVEL_ENCODING

    restored = deserialize_preprocessing_spec(serialized)
    assert restored == spec
    assert np.array_equal(
        transform_features(fixture_features(), spec),
        transform_features(fixture_features(), restored),
    )


def test_fit_preprocessing_spec_uses_training_rows_only_and_transform_never_refits():
    training_a = fixture_features()
    training_a["titleLength"] = 10
    training_b = fixture_features()
    training_b["titleLength"] = 20

    spec = fit_preprocessing_spec([training_a, training_b])
    assert spec.scale_numeric is True
    assert spec.numeric_means is not None and len(spec.numeric_means) == len(NUMERIC_INTEGER_FEATURES)
    assert spec.numeric_stds is not None and len(spec.numeric_stds) == len(NUMERIC_INTEGER_FEATURES)

    title_position = NUMERIC_INTEGER_FEATURES.index("titleLength")
    title_column = NUMERIC_OUTPUT_INDICES["titleLength"]
    assert spec.numeric_means[title_position] == pytest.approx(15.0)
    assert spec.numeric_stds[title_position] == pytest.approx(5.0)

    # dueWeekday is constant (4) in both training rows: mean=4, std stored as 1.
    weekday_position = NUMERIC_INTEGER_FEATURES.index("dueWeekday")
    weekday_column = NUMERIC_OUTPUT_INDICES["dueWeekday"]
    assert spec.numeric_means[weekday_position] == pytest.approx(4.0)
    assert spec.numeric_stds[weekday_position] == 1.0

    transformed_a = transform_features(training_a, spec)
    transformed_b = transform_features(training_b, spec)
    assert transformed_a.dtype == np.float32
    assert transformed_a[title_column] == pytest.approx(-1.0)
    assert transformed_b[title_column] == pytest.approx(1.0)
    assert transformed_a[weekday_column] == pytest.approx(0.0)

    # A held-out row uses the training-fitted parameters and cannot mutate them.
    held_out = fixture_features()
    held_out["titleLength"] = 30
    before = serialize_preprocessing_spec(spec)
    transformed_held_out = transform_features(held_out, spec)
    assert transformed_held_out[title_column] == pytest.approx(3.0)
    after = serialize_preprocessing_spec(spec)
    assert before == after
    assert spec.numeric_means[title_position] == pytest.approx(15.0)
    assert spec.numeric_stds[title_position] == pytest.approx(5.0)

    restored = deserialize_preprocessing_spec(before)
    assert restored == spec
    assert np.array_equal(transform_features(held_out, restored), transformed_held_out)


def test_fit_without_scaling_returns_unscaled_spec_and_rejects_empty_training_data():
    spec = fit_preprocessing_spec([fixture_features()], scale_numeric=False)
    assert spec == default_preprocessing_spec()
    assert np.array_equal(
        transform_features(fixture_features(), spec),
        transform_features(fixture_features()),
    )

    with pytest.raises(PreprocessingError, match="empty training"):
        fit_preprocessing_spec([])
    with pytest.raises(PreprocessingError, match="empty training"):
        fit_preprocessing_spec([], scale_numeric=False)
    with pytest.raises(PreprocessingError):
        fit_preprocessing_spec("not a list of features")
    with pytest.raises(PreprocessingError):
        fit_preprocessing_spec([fixture_features()], scale_numeric="yes")


def test_fit_preprocessing_spec_validates_all_training_rows_first():
    good = fixture_features()
    bad = fixture_features()
    bad["category"] = "unknown"
    with pytest.raises(SchemaValidationError, match="category"):
        fit_preprocessing_spec([good, bad])


def test_invalid_or_incompatible_specs_fail_closed():
    with pytest.raises(PreprocessingError, match="spec_version"):
        transform_features(
            fixture_features(),
            PreprocessingSpec(spec_version="other-version"),
        )

    with pytest.raises(PreprocessingError, match="requires numeric_means"):
        transform_features(fixture_features(), PreprocessingSpec(scale_numeric=True))

    with pytest.raises(PreprocessingError, match="positive"):
        transform_features(
            fixture_features(),
            PreprocessingSpec(
                scale_numeric=True,
                numeric_means=tuple(0.0 for _ in NUMERIC_INTEGER_FEATURES),
                numeric_stds=tuple(
                    0.0 if index == 0 else 1.0
                    for index in range(len(NUMERIC_INTEGER_FEATURES))
                ),
            ),
        )

    with pytest.raises(PreprocessingError):
        transform_features(fixture_features(), "not a spec")

    with pytest.raises(PreprocessingError, match="JSON"):
        deserialize_preprocessing_spec("{not json")

    payload = json.loads(serialize_preprocessing_spec(default_preprocessing_spec()))
    payload["extra_key"] = 1
    with pytest.raises(PreprocessingError, match="extra_key"):
        PreprocessingSpec.from_dict(payload)

    payload = json.loads(serialize_preprocessing_spec(default_preprocessing_spec()))
    payload["phase1_level_encoding"]["low"] = 9.0
    with pytest.raises(PreprocessingError, match="phase1_level_encoding"):
        deserialize_preprocessing_spec(json.dumps(payload))
