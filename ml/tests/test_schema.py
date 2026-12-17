"""Schema/feature-contract tests for P4.1a.

The JSONL fixture is explicitly synthetic and is used only for schema and
validator testing. It is never training data for a model.
"""

from __future__ import annotations

import copy
from datetime import date
import json
from pathlib import Path
import sys

import pytest

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from dealbridge_ml.schema import (  # noqa: E402
    DATASET_SCHEMA_VERSION,
    FEATURE_NAMES,
    LABEL_KEYS,
    ROW_ENVELOPE_KEYS,
    SchemaValidationError,
    VALIDATION_KEYS,
    parse_strict_date,
    validate_record,
    validate_record_id,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "valid_synthetic_dataset.jsonl"


def fixture_rows():
    return [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines()]


def valid_row():
    return copy.deepcopy(fixture_rows()[0])


def set_path(row, path, value):
    target = row
    parts = path.split(".")
    for part in parts[:-1]:
        target = target[part]
    target[parts[-1]] = value


def expect_invalid(record, fragment=None):
    with pytest.raises(SchemaValidationError) as excinfo:
        validate_record(record)
    if fragment is not None:
        assert fragment in str(excinfo.value), str(excinfo.value)
    return excinfo.value


def test_schema_versions_and_feature_contract_are_exact():
    assert DATASET_SCHEMA_VERSION == "dealbridge-training-dataset-v1"
    assert FEATURE_NAMES == (
        "leadTimeDays",
        "dueWeekday",
        "dueDayOfMonth",
        "dueIsMonthEnd",
        "category",
        "titleLength",
        "descriptionLength",
        "descriptionWordCount",
        "hasAcceptanceCriteria",
        "acceptanceCriteriaLength",
        "obligationCount",
        "obligationTotalLength",
        "phase1ScoreAtCreation",
        "phase1LevelAtCreation",
        "phase1FactorCountAtCreation",
    )
    assert len(FEATURE_NAMES) == 15
    assert ROW_ENVELOPE_KEYS == (
        "schemaVersion",
        "recordId",
        "createdAtDate",
        "promisedDueDate",
        "validation",
        "features",
        "label",
    )
    assert VALIDATION_KEYS == ("actualCompletionDate", "delayDurationDays", "outcome")
    assert LABEL_KEYS == ("isLate",)


def test_every_fixture_row_validates_and_is_returned_unchanged():
    rows = fixture_rows()
    assert len(rows) == 5
    assert FIXTURE.name == "valid_synthetic_dataset.jsonl"
    for row in rows:
        assert validate_record(row) is row
    assert sum(row["label"]["isLate"] for row in rows) == 3


@pytest.mark.parametrize("key", ROW_ENVELOPE_KEYS)
def test_every_row_envelope_key_is_required(key):
    row = valid_row()
    del row[key]
    expect_invalid(row, key)


def test_extra_row_envelope_keys_are_rejected():
    row = valid_row()
    row["customer"] = "Synthetic Example Corp"
    expect_invalid(row, "unexpected key(s): customer")


@pytest.mark.parametrize("key", VALIDATION_KEYS)
def test_every_validation_key_is_required(key):
    row = valid_row()
    del row["validation"][key]
    expect_invalid(row, key)


def test_extra_validation_keys_are_rejected():
    row = valid_row()
    row["validation"]["closureNotes"] = "should never be accepted"
    expect_invalid(row, "unexpected key(s): closureNotes")


def test_label_requires_exact_is_late_key():
    row = valid_row()
    del row["label"]["isLate"]
    expect_invalid(row, "isLate")

    row = valid_row()
    row["label"]["isLate"] = False
    row["label"]["confidence"] = 0.9
    expect_invalid(row, "unexpected key(s): confidence")


@pytest.mark.parametrize("key", FEATURE_NAMES)
def test_every_feature_key_is_required(key):
    row = valid_row()
    del row["features"][key]
    expect_invalid(row, key)


def test_extra_feature_keys_are_rejected_even_if_looking_like_metadata():
    for extra_key in ("semanticEmbedding", "status", "updatedAt", "customer", "delayDurationDays"):
        row = valid_row()
        row["features"][extra_key] = 1
        expect_invalid(row, extra_key)


@pytest.mark.parametrize(
    "value",
    [
        "dealbridge-training-dataset-v2",
        "dealbridge-training-dataset-v1 ",
        "dealbridge-training-dataset-v1\n",
        "",
        None,
        1,
    ],
)
def test_schema_version_must_be_the_exact_string(value):
    row = valid_row()
    row["schemaVersion"] = value
    expect_invalid(row, "schemaVersion")


@pytest.mark.parametrize(
    "value",
    [None, [], "row", 4, True],
)
def test_row_must_be_a_json_object(value):
    expect_invalid(value, "row must be a JSON object")


@pytest.mark.parametrize("field", ["features", "validation", "label"])
def test_nested_containers_must_be_json_objects(field):
    row = valid_row()
    row[field] = []
    expect_invalid(row, f"row.{field} must be a JSON object")


@pytest.mark.parametrize(
    "record_id",
    [
        "0000000000000000",
        "0123456789abcdef",
        "ffffffffffffffff",
    ],
)
def test_valid_record_ids_are_accepted(record_id):
    row = valid_row()
    row["recordId"] = record_id
    assert validate_record(row)["recordId"] == record_id
    assert validate_record_id(record_id) == record_id


@pytest.mark.parametrize(
    "record_id",
    [
        "12FA2B16A8F764F7",  # uppercase is not the lowercase hex contract
        "12fa2b16a8f764f",  # 15 chars
        "12fa2b16a8f764f70",  # 17 chars
        "12fa2b16a8f764fg",  # non-hex character
        "12fa2b16a8f764f7\n",
        " 12fa2b16a8f764f7",
        "12fa2b16a8f764f7 ",
        "",
        None,
        12345,
    ],
)
def test_invalid_record_ids_are_rejected(record_id):
    row = valid_row()
    row["recordId"] = record_id
    expect_invalid(row, "recordId")
    with pytest.raises(SchemaValidationError):
        validate_record_id(record_id)


@pytest.mark.parametrize(
    "value",
    ["2024-02-29", "2000-02-29", "2026-01-05", "2026-12-31", "0001-01-01", "9999-12-31"],
)
def test_parse_strict_date_accepts_real_calendar_dates(value):
    parsed = parse_strict_date(value, "testDate")
    assert isinstance(parsed, date)
    assert parsed.isoformat() == value


@pytest.mark.parametrize(
    "value",
    [
        "2026-02-29",  # 2026 is not a leap year
        "1900-02-29",  # century not divisible by 400
        "2026-02-30",
        "2026-04-31",
        "2026-13-01",
        "2026-00-01",
        "2026-01-00",
        "2026-01-32",
        "2026-2-05",
        "2026-02-5",
        "20260205",
        "2026-02-05T00:00:00Z",
        " 2026-02-05",
        "2026-02-05 ",
        "2026/02/05",
        "0000-01-01",
        "",
        None,
        20260205,
    ],
)
def test_parse_strict_date_rejects_non_strict_or_impossible_dates(value):
    with pytest.raises(SchemaValidationError, match="testDate"):
        parse_strict_date(value, "testDate")


@pytest.mark.parametrize("field", ["createdAtDate", "promisedDueDate"])
def test_record_rejects_invalid_top_level_dates(field):
    row = valid_row()
    row[field] = "2026-02-30"
    expect_invalid(row, field)


def test_record_rejects_invalid_actual_completion_date():
    row = valid_row()
    row["validation"]["actualCompletionDate"] = "2026-13-01"
    expect_invalid(row, "actualCompletionDate")


@pytest.mark.parametrize(
    "path",
    [
        "features.leadTimeDays",
        "features.dueWeekday",
        "features.dueDayOfMonth",
        "features.titleLength",
        "features.descriptionLength",
        "features.descriptionWordCount",
        "features.acceptanceCriteriaLength",
        "features.obligationCount",
        "features.obligationTotalLength",
        "features.phase1ScoreAtCreation",
        "features.phase1FactorCountAtCreation",
        "validation.delayDurationDays",
    ],
)
@pytest.mark.parametrize("bad_value", [True, False, 1.0, "1", None, [1]])
def test_integral_fields_reject_bools_floats_and_other_types(path, bad_value):
    row = valid_row()
    set_path(row, path, bad_value)
    expect_invalid(row, path.split(".")[-1])


@pytest.mark.parametrize(
    "path",
    [
        "features.dueIsMonthEnd",
        "features.hasAcceptanceCriteria",
        "label.isLate",
    ],
)
@pytest.mark.parametrize("bad_value", [0, 1, "false", "true", None, []])
def test_boolean_fields_reject_non_booleans(path, bad_value):
    row = valid_row()
    set_path(row, path, bad_value)
    expect_invalid(row, path.split(".")[-1])


@pytest.mark.parametrize("bad_value", [None, 1, [], {}, "Feature", "not-a-category", ""])
def test_category_must_be_one_of_the_fixed_enum(bad_value):
    row = valid_row()
    row["features"]["category"] = bad_value
    expect_invalid(row, "category")


@pytest.mark.parametrize(
    "category",
    [
        "feature",
        "integration",
        "customization",
        "delivery",
        "migration",
        "support",
        "training",
        "other",
    ],
)
def test_all_eight_categories_are_accepted(category):
    row = valid_row()
    row["features"]["category"] = category
    assert validate_record(row)["features"]["category"] == category


@pytest.mark.parametrize("bad_value", [None, 1, "severe", "LOW", ""])
def test_phase1_level_must_be_one_of_the_fixed_enum(bad_value):
    row = valid_row()
    row["features"]["phase1LevelAtCreation"] = bad_value
    expect_invalid(row, "phase1LevelAtCreation")


@pytest.mark.parametrize(
    "path",
    [
        "features.titleLength",
        "features.descriptionLength",
        "features.descriptionWordCount",
        "features.acceptanceCriteriaLength",
        "features.obligationCount",
        "features.obligationTotalLength",
    ],
)
def test_lengths_and_counts_cannot_be_negative(path):
    row = valid_row()
    set_path(row, path, -1)
    expect_invalid(row, path.split(".")[-1])


@pytest.mark.parametrize("value", [-1, 101])
def test_phase1_score_is_bounded_zero_to_one_hundred(value):
    row = valid_row()
    row["features"]["phase1ScoreAtCreation"] = value
    expect_invalid(row, "phase1ScoreAtCreation")


@pytest.mark.parametrize(
    ("score", "level"),
    [
        (0, "low"),
        (24, "low"),
        (25, "medium"),
        (49, "medium"),
        (50, "high"),
        (74, "high"),
        (75, "critical"),
        (100, "critical"),
    ],
)
def test_phase1_level_boundaries_are_consistent_with_score(score, level):
    row = valid_row()
    row["features"]["phase1ScoreAtCreation"] = score
    row["features"]["phase1LevelAtCreation"] = level
    validate_record(row)


@pytest.mark.parametrize(
    ("score", "wrong_level"),
    [(0, "medium"), (24, "medium"), (25, "low"), (49, "high"), (50, "medium"), (74, "critical"), (75, "high"), (100, "high")],
)
def test_phase1_level_mismatch_is_rejected(score, wrong_level):
    row = valid_row()
    row["features"]["phase1ScoreAtCreation"] = score
    row["features"]["phase1LevelAtCreation"] = wrong_level
    expect_invalid(row, "phase1LevelAtCreation")


@pytest.mark.parametrize("value", [-1, 6])
def test_phase1_factor_count_is_bounded_for_the_creation_snapshot(value):
    row = valid_row()
    row["features"]["phase1FactorCountAtCreation"] = value
    expect_invalid(row, "phase1FactorCountAtCreation")


@pytest.mark.parametrize("value", [0, 5])
def test_phase1_factor_count_accepts_bounded_valid_values(value):
    row = valid_row()
    row["features"]["phase1FactorCountAtCreation"] = value
    validate_record(row)


def test_lead_time_days_must_match_the_dates():
    row = valid_row()
    row["features"]["leadTimeDays"] = 32
    expect_invalid(row, "leadTimeDays")


def test_negative_lead_time_is_allowed_when_promise_precedes_creation():
    row = valid_row()
    row["createdAtDate"] = "2026-02-10"
    row["promisedDueDate"] = "2026-02-05"
    row["features"]["leadTimeDays"] = -5
    # Actual completion must still be on/after creation; the completed row is
    # therefore late relative to the promise (a valid late fulfilled example).
    row["validation"]["actualCompletionDate"] = "2026-02-10"
    row["validation"]["delayDurationDays"] = 5
    row["label"]["isLate"] = True
    validate_record(row)


def test_completion_before_creation_is_rejected_as_an_impossible_date_sequence():
    row = valid_row()
    row["validation"]["actualCompletionDate"] = "2026-01-04"
    expect_invalid(row, "cannot be before")

    row = valid_row()
    row["createdAtDate"] = "2026-02-10"
    row["promisedDueDate"] = "2026-02-05"
    row["features"]["leadTimeDays"] = -5
    # Completion is still before creation even though delay recomputes to 0.
    row["validation"]["actualCompletionDate"] = "2026-02-05"
    expect_invalid(row, "cannot be before")


def test_completion_on_creation_date_is_allowed():
    row = valid_row()
    row["validation"]["actualCompletionDate"] = row["createdAtDate"]
    validate_record(row)


@pytest.mark.parametrize(
    ("path", "value", "fragment"),
    [
        ("features.dueWeekday", 0, "dueWeekday"),
        ("features.dueWeekday", 7, "dueWeekday"),
        ("features.dueDayOfMonth", 6, "dueDayOfMonth"),
        ("features.dueDayOfMonth", 0, "dueDayOfMonth"),
        ("features.dueDayOfMonth", 32, "dueDayOfMonth"),
        ("features.dueIsMonthEnd", True, "dueIsMonthEnd"),
        ("features.hasAcceptanceCriteria", False, "hasAcceptanceCriteria"),
    ],
)
def test_date_derived_and_criteria_consistency_checks(path, value, fragment):
    row = valid_row()
    set_path(row, path, value)
    expect_invalid(row, fragment)


def test_acceptance_criteria_absent_is_consistent_when_both_fields_agree():
    row = valid_row()
    row["features"]["hasAcceptanceCriteria"] = False
    row["features"]["acceptanceCriteriaLength"] = 0
    validate_record(row)

    row = valid_row()
    row["features"]["hasAcceptanceCriteria"] = True
    row["features"]["acceptanceCriteriaLength"] = 0
    expect_invalid(row, "hasAcceptanceCriteria")


def test_label_must_match_delay_duration():
    row = valid_row()
    row["label"]["isLate"] = True
    expect_invalid(row, "isLate")

    late_row = copy.deepcopy(fixture_rows()[1])
    late_row["label"]["isLate"] = False
    expect_invalid(late_row, "isLate")


def test_delay_duration_must_match_the_dates():
    row = valid_row()
    row["validation"]["delayDurationDays"] = 1
    expect_invalid(row, "delayDurationDays")

    late_row = copy.deepcopy(fixture_rows()[1])
    late_row["validation"]["delayDurationDays"] = 4
    expect_invalid(late_row, "delayDurationDays")


@pytest.mark.parametrize("outcome", ["cancelled", "partially_fulfilled", "fulfilled ", "FULFILLED", "", None, 1])
def test_outcome_must_be_one_of_the_binary_outcomes(outcome):
    row = valid_row()
    row["validation"]["outcome"] = outcome
    expect_invalid(row, "outcome")


def test_late_fulfilled_is_valid_and_positive():
    row = copy.deepcopy(fixture_rows()[1])
    assert row["validation"]["outcome"] == "fulfilled"
    assert row["validation"]["delayDurationDays"] == 3
    assert row["label"]["isLate"] is True
    validate_record(row)


def test_delayed_outcome_requires_a_positive_delay():
    row = valid_row()
    row["validation"]["outcome"] = "delayed"
    expect_invalid(row, "delayed")


def test_delayed_outcome_accepts_positive_delay():
    row = copy.deepcopy(fixture_rows()[2])
    assert row["validation"]["outcome"] == "delayed"
    assert row["validation"]["delayDurationDays"] == 5
    validate_record(row)
