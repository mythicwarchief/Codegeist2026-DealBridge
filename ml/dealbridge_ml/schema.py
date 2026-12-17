"""Strict schema and feature contract for P4 training datasets.

This module mirrors the P4.0 export contract in
``src/intelligence/trainingData.js`` (schema version
``dealbridge-training-dataset-v1``). It intentionally uses only the Python
standard library and performs no fitting, training or I/O.

The validator is strict on purpose:

* only the exact row-envelope keys are accepted;
* only the exact 15 feature keys are accepted;
* JSON booleans are not integers and JSON floats are not integers;
* dates must be real calendar dates in strict ``YYYY-MM-DD`` form;
* derived/date/label invariants that the P4.0 export guarantees are re-checked
  so a damaged or mislabelled row cannot silently reach a model.
"""

from __future__ import annotations

from datetime import date, timedelta
import re
from typing import Any

# Bump only when the exported JSONL shape or feature semantics change.
DATASET_SCHEMA_VERSION = "dealbridge-training-dataset-v1"

# Exact row envelope. Order here documents the export order; validation uses
# sets so extra or missing keys are both rejected.
ROW_ENVELOPE_KEYS = (
    "schemaVersion",
    "recordId",
    "createdAtDate",
    "promisedDueDate",
    "validation",
    "features",
    "label",
)

VALIDATION_KEYS = (
    "actualCompletionDate",
    "delayDurationDays",
    "outcome",
)

LABEL_KEYS = ("isLate",)

# Exact 15-feature contract from buildFeatures() in trainingData.js. Keep this
# tuple in the same order as the JS export object and never infer features from
# label/validation fields.
FEATURE_NAMES = (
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

# Keep the canonical order explicit so preprocessing and future ONNX export
# never depend on set iteration order.
CATEGORY_VALUES = (
    "feature",
    "integration",
    "customization",
    "delivery",
    "migration",
    "support",
    "training",
    "other",
)
VALID_CATEGORIES = frozenset(CATEGORY_VALUES)

PHASE1_LEVEL_VALUES = ("low", "medium", "high", "critical")
VALID_PHASE1_LEVELS = frozenset(PHASE1_LEVEL_VALUES)

# Only fulfilled/delayed closures enter the binary training population.
VALID_BINARY_OUTCOMES = frozenset({"fulfilled", "delayed"})

# recordId is the first 16 lowercase hex characters of a salted SHA-256.
RECORD_ID_PATTERN = re.compile(r"^[0-9a-f]{16}$")
DATE_PATTERN = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")

# Under riskEngine.js with the creation-time snapshot (`status: 'pending'`,
# `today = createdAtDate`, no Jira fields) at most five factors can apply.
MAX_PHASE1_FACTOR_COUNT = 5


class SchemaValidationError(ValueError):
    """Raised when one training-dataset row violates the P4.0 contract."""


def _format_key_list(keys: Any) -> str:
    return ", ".join(sorted(str(key) for key in keys))


def _require_object(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SchemaValidationError(f"{path} must be a JSON object.")
    for key in value:
        if not isinstance(key, str):
            raise SchemaValidationError(f"{path} contains a non-string JSON key.")
    return value


def _require_exact_keys(
    value: Any,
    expected_keys: tuple[str, ...],
    path: str,
) -> dict[str, Any]:
    obj = _require_object(value, path)
    expected = set(expected_keys)
    actual = set(obj.keys())
    missing = expected - actual
    extra = actual - expected
    if missing or extra:
        details: list[str] = []
        if missing:
            details.append(f"missing key(s): {_format_key_list(missing)}")
        if extra:
            details.append(f"unexpected key(s): {_format_key_list(extra)}")
        raise SchemaValidationError(f"{path} keys are invalid ({'; '.join(details)}).")
    return obj


def _require_int(
    value: Any,
    path: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    # type(...) is int deliberately rejects bool (bool subclasses int) and
    # floats such as 31.0, which Python's isinstance(value, int) would not.
    if type(value) is not int:
        raise SchemaValidationError(f"{path} must be an integer.")
    if minimum is not None and value < minimum:
        raise SchemaValidationError(f"{path} must be at least {minimum}.")
    if maximum is not None and value > maximum:
        raise SchemaValidationError(f"{path} must be at most {maximum}.")
    return value


def _require_bool(value: Any, path: str) -> bool:
    if type(value) is not bool:
        raise SchemaValidationError(f"{path} must be a boolean.")
    return value


def _require_str(value: Any, path: str) -> str:
    if type(value) is not str:
        raise SchemaValidationError(f"{path} must be a string.")
    return value


def parse_strict_date(value: Any, field_name: str) -> date:
    """Parse a strict ``YYYY-MM-DD`` value and verify it is a real date.

    ``datetime.date.fromisoformat`` alone accepts some non-canonical forms on
    newer Python versions, so the shape is checked explicitly first.
    """
    if type(value) is not str or DATE_PATTERN.fullmatch(value) is None:
        raise SchemaValidationError(f"{field_name} must use the YYYY-MM-DD format.")
    year, month, day = (int(part) for part in value.split("-"))
    try:
        return date(year, month, day)
    except ValueError as error:
        raise SchemaValidationError(
            f"{field_name} must be a real calendar date: {value!r}."
        ) from error


def validate_record_id(value: Any) -> str:
    """Validate the anonymised record identifier format."""
    if type(value) is not str or RECORD_ID_PATTERN.fullmatch(value) is None:
        raise SchemaValidationError(
            "recordId must be exactly 16 lowercase hexadecimal characters."
        )
    return value


def level_for_score(score: int) -> str:
    """Mirror levelForScore() in src/riskEngine.js."""
    if score >= 75:
        return "critical"
    if score >= 50:
        return "high"
    if score >= 25:
        return "medium"
    return "low"


def _validate_feature_fields(features: Any, path: str) -> dict[str, Any]:
    """Validate feature keys, types, ranges, enums and within-feature invariants.

    Date-derived feature checks need the row dates and are applied separately by
    :func:`validate_record`. Keeping the two layers separate lets preprocessing
    accept only the ``features`` object while still enforcing its full local
    contract.
    """
    obj = _require_exact_keys(features, FEATURE_NAMES, path)

    _require_int(obj["leadTimeDays"], f"{path}.leadTimeDays")
    _require_int(obj["dueWeekday"], f"{path}.dueWeekday", minimum=0, maximum=6)
    _require_int(
        obj["dueDayOfMonth"], f"{path}.dueDayOfMonth", minimum=1, maximum=31
    )
    _require_bool(obj["dueIsMonthEnd"], f"{path}.dueIsMonthEnd")

    category = _require_str(obj["category"], f"{path}.category")
    if category not in VALID_CATEGORIES:
        raise SchemaValidationError(
            f"{path}.category must be one of: {_format_key_list(VALID_CATEGORIES)}."
        )

    _require_int(obj["titleLength"], f"{path}.titleLength", minimum=0)
    _require_int(obj["descriptionLength"], f"{path}.descriptionLength", minimum=0)
    _require_int(obj["descriptionWordCount"], f"{path}.descriptionWordCount", minimum=0)

    has_acceptance_criteria = _require_bool(
        obj["hasAcceptanceCriteria"], f"{path}.hasAcceptanceCriteria"
    )
    acceptance_criteria_length = _require_int(
        obj["acceptanceCriteriaLength"], f"{path}.acceptanceCriteriaLength", minimum=0
    )
    _require_int(obj["obligationCount"], f"{path}.obligationCount", minimum=0)
    _require_int(obj["obligationTotalLength"], f"{path}.obligationTotalLength", minimum=0)

    phase1_score = _require_int(
        obj["phase1ScoreAtCreation"], f"{path}.phase1ScoreAtCreation", minimum=0, maximum=100
    )
    phase1_level = _require_str(
        obj["phase1LevelAtCreation"], f"{path}.phase1LevelAtCreation"
    )
    if phase1_level not in VALID_PHASE1_LEVELS:
        raise SchemaValidationError(
            f"{path}.phase1LevelAtCreation must be one of: "
            f"{_format_key_list(VALID_PHASE1_LEVELS)}."
        )
    _require_int(
        obj["phase1FactorCountAtCreation"],
        f"{path}.phase1FactorCountAtCreation",
        minimum=0,
        maximum=MAX_PHASE1_FACTOR_COUNT,
    )

    if has_acceptance_criteria is not (acceptance_criteria_length > 0):
        raise SchemaValidationError(
            f"{path}.hasAcceptanceCriteria must match acceptanceCriteriaLength > 0."
        )

    expected_level = level_for_score(phase1_score)
    if phase1_level != expected_level:
        raise SchemaValidationError(
            f"{path}.phase1LevelAtCreation is {phase1_level!r}, expected "
            f"{expected_level!r} for phase1ScoreAtCreation {phase1_score}."
        )

    return obj


def validate_features(features: Any) -> dict[str, Any]:
    """Validate a standalone ``features`` object against the P4.0 contract.

    Only the exact 15 feature keys are accepted; row metadata, labels and
    validation fields are rejected. Date-derived feature checks remain part of
    :func:`validate_record` because they need the row dates.
    """
    return _validate_feature_fields(features, "features")


def _validate_features(features: Any, promised_date: date, created_date: date) -> None:
    path = "row.features"
    obj = _validate_feature_fields(features, path)

    lead_time_days = obj["leadTimeDays"]
    due_weekday = obj["dueWeekday"]
    due_day_of_month = obj["dueDayOfMonth"]
    due_is_month_end = obj["dueIsMonthEnd"]

    # Re-check everything the P4.0 feature builder derives from the dates.
    expected_lead_time = (promised_date - created_date).days
    if lead_time_days != expected_lead_time:
        raise SchemaValidationError(
            f"{path}.leadTimeDays is {lead_time_days}, expected {expected_lead_time} "
            "from createdAtDate to promisedDueDate."
        )

    # JavaScript getUTCDay() is Sunday=0; Python date.weekday() is Monday=0.
    expected_weekday = (promised_date.weekday() + 1) % 7
    if due_weekday != expected_weekday:
        raise SchemaValidationError(
            f"{path}.dueWeekday is {due_weekday}, expected {expected_weekday} "
            "for promisedDueDate."
        )
    if due_day_of_month != promised_date.day:
        raise SchemaValidationError(
            f"{path}.dueDayOfMonth is {due_day_of_month}, expected "
            f"{promised_date.day} for promisedDueDate."
        )

    next_day = promised_date + timedelta(days=1)
    expected_month_end = next_day.month != promised_date.month
    if due_is_month_end is not expected_month_end:
        raise SchemaValidationError(
            f"{path}.dueIsMonthEnd is {str(due_is_month_end).lower()}, expected "
            f"{str(expected_month_end).lower()} for promisedDueDate."
        )


def _validate_validation_and_label(
    validation: Any,
    label: Any,
    promised_date: date,
    created_date: date,
) -> None:
    validation_obj = _require_exact_keys(validation, VALIDATION_KEYS, "row.validation")
    label_obj = _require_exact_keys(label, LABEL_KEYS, "row.label")

    actual_completion_date = parse_strict_date(
        validation_obj["actualCompletionDate"], "row.validation.actualCompletionDate"
    )
    # A commitment cannot be completed before it was created. This is an
    # impossible temporal sequence, not a valid early delivery.
    if actual_completion_date < created_date:
        raise SchemaValidationError(
            "row.validation.actualCompletionDate "
            f"({actual_completion_date.isoformat()}) cannot be before "
            f"row.createdAtDate ({created_date.isoformat()})."
        )
    delay_duration_days = _require_int(
        validation_obj["delayDurationDays"],
        "row.validation.delayDurationDays",
        minimum=0,
    )
    outcome = _require_str(validation_obj["outcome"], "row.validation.outcome")
    if outcome not in VALID_BINARY_OUTCOMES:
        raise SchemaValidationError(
            "row.validation.outcome must be one of: "
            f"{_format_key_list(VALID_BINARY_OUTCOMES)}."
        )
    is_late = _require_bool(label_obj["isLate"], "row.label.isLate")

    # The stored delay is derived as max(0, actual - promised) and checked
    # against the consecutive closure dates.
    raw_difference = (actual_completion_date - promised_date).days
    expected_delay = max(0, raw_difference)
    if delay_duration_days != expected_delay:
        raise SchemaValidationError(
            f"row.validation.delayDurationDays is {delay_duration_days}, expected "
            f"{expected_delay} from promisedDueDate to actualCompletionDate."
        )

    # A delayed closure is only complete when the completion is genuinely
    # after the promise; a fulfilled closure may be on time or late.
    if outcome == "delayed" and delay_duration_days <= 0:
        raise SchemaValidationError(
            "row.validation.outcome 'delayed' requires a positive delayDurationDays."
        )

    expected_is_late = delay_duration_days > 0
    if is_late is not expected_is_late:
        raise SchemaValidationError(
            f"row.label.isLate is {str(is_late).lower()}, expected "
            f"{str(expected_is_late).lower()} from delayDurationDays {delay_duration_days}."
        )


def validate_record(row: Any) -> dict[str, Any]:
    """Validate one parsed JSONL training row and return it unchanged.

    Raises :class:`SchemaValidationError` with a field path on the first
    violation. This function never reads raw text, customer data, closure
    notes or any field outside the strict P4.0 row envelope.
    """
    obj = _require_exact_keys(row, ROW_ENVELOPE_KEYS, "row")

    schema_version = _require_str(obj["schemaVersion"], "row.schemaVersion")
    if schema_version != DATASET_SCHEMA_VERSION:
        raise SchemaValidationError(
            f"row.schemaVersion must be {DATASET_SCHEMA_VERSION!r}, got {schema_version!r}."
        )

    validate_record_id(obj["recordId"])

    created_date = parse_strict_date(obj["createdAtDate"], "row.createdAtDate")
    promised_date = parse_strict_date(obj["promisedDueDate"], "row.promisedDueDate")

    _validate_features(obj["features"], promised_date, created_date)
    _validate_validation_and_label(
        obj["validation"], obj["label"], promised_date, created_date
    )

    return obj
