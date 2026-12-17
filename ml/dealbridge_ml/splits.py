"""Deterministic chronological splitting for DealBridge P4 training data.

The P4.0 export provides three date fields:

* ``createdAtDate`` — when the commitment and its creation-time features exist;
* ``promisedDueDate`` — the promised completion date;
* ``validation.actualCompletionDate`` — when the closure outcome is observable.

Splitting only by ``createdAtDate`` is not sufficient: a row created before a
cutoff may not have finished (its label may not be known) until after that
cutoff. This module therefore uses explicit whole-day cutoffs with outcome
availability rules:

* training rows need outcome completed by ``training_cutoff``;
* validation rows need outcome completed by ``validation_cutoff``;
* test rows are selected strictly by creation date after ``validation_cutoff``
  and their final outcomes are used retrospectively only for final test
  evaluation (never for preprocessing fitting, model selection, calibration or
  threshold tuning).

Rows created by a cutoff whose outcomes complete after that cutoff are reported
explicitly as right-censored/unavailable for that simulated cutoff.

This is a documented historical simulation over the fields available in the
export, not a claim that we can reconstruct every historical information
availability detail. See ``LIMITATIONS`` below and in ``ml/README.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Iterable, Sequence

from .schema import SchemaValidationError, parse_strict_date, validate_record


class SplitError(ValueError):
    """Raised when a temporal split is invalid or cannot support evaluation."""


# These limitations are intentionally returned in the split report and
# documented in ml/README.md so downstream reports cannot overclaim.
LIMITATIONS = (
    "Dates are day-granular: createdAtDate and actualCompletionDate do not "
    "record the exact time a label became observable.",
    "The export contains creation-time feature values but not snapshots of "
    "when every source field was last edited or when external evidence was available.",
    "Outcome availability is approximated by actualCompletionDate <= cutoff date; "
    "the export does not confirm historical label availability independently.",
    "Rows created by the training cutoff whose outcomes completed later are excluded "
    "as right-censored for the training cutoff.",
    "Rows created inside the validation window whose outcomes completed after "
    "validation_cutoff are excluded as right-censored for validation.",
    "Test rows are selected strictly by creation date after validation_cutoff; their "
    "final outcomes are observed retrospectively and may be used only for final test "
    "evaluation, never for preprocessing fitting, model selection, calibration or "
    "threshold tuning.",
    "Deleted or never-exported commitments are absent (survivorship bias), and the "
    "split cannot recreate information that was not captured in the export.",
    "This is a documented temporal simulation, not a leakage-proof reconstruction "
    "of everything known at a historical point in time.",
)


@dataclass(frozen=True)
class TemporalSplit:
    """Deterministic split result plus a JSON-serializable audit report.

    ``excluded_unavailable`` is the combined list of right-censored rows across
    both simulated cutoffs. The two dedicated fields and the report's
    ``right_censored`` section identify which simulated cutoff each row missed.
    """

    train: tuple[dict[str, Any], ...]
    validation: tuple[dict[str, Any], ...]
    test: tuple[dict[str, Any], ...]
    excluded_unavailable: tuple[dict[str, Any], ...]
    excluded_unavailable_training_cutoff: tuple[dict[str, Any], ...]
    excluded_unavailable_validation_cutoff: tuple[dict[str, Any], ...]
    report: dict[str, Any]


def _coerce_cutoff(value: Any, field_name: str) -> date:
    if isinstance(value, str):
        try:
            return parse_strict_date(value, field_name)
        except SchemaValidationError as error:
            raise SplitError(str(error)) from error
    # type(...) is date deliberately rejects datetime.datetime subclasses.
    if type(value) is date:
        return value
    raise SplitError(
        f"{field_name} must be a strict YYYY-MM-DD string or datetime.date."
    )


def _validate_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(records, (str, bytes, dict)) or records is None:
        raise SplitError("records must be a sequence of validated dataset rows.")
    try:
        raw_records = list(records)
    except TypeError as error:
        raise SplitError(
            "records must be a sequence of validated dataset rows."
        ) from error
    if not raw_records:
        raise SplitError("cannot split an empty dataset.")

    validated: list[dict[str, Any]] = []
    seen_record_ids: dict[str, int] = {}
    for index, row in enumerate(raw_records, start=1):
        try:
            record = validate_record(row)
        except SchemaValidationError as error:
            raise SplitError(f"record {index}: {error}") from error
        record_id = record["recordId"]
        if record_id in seen_record_ids:
            raise SplitError(
                f"record {index}: duplicate recordId {record_id} "
                f"(first seen at record {seen_record_ids[record_id]})."
            )
        seen_record_ids[record_id] = index
        validated.append(record)
    return validated


def _class_distribution(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    late = sum(1 for row in rows if row["label"]["isLate"] is True)
    on_time = len(rows) - late
    return {
        "count": len(rows),
        "late_count": late,
        "on_time_count": on_time,
        "late_prevalence": (late / len(rows)) if rows else None,
    }


def _partition_summary(name: str, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    created_dates = sorted(row["createdAtDate"] for row in rows)
    promised_dates = sorted(row["promisedDueDate"] for row in rows)
    completion_dates = sorted(
        row["validation"]["actualCompletionDate"] for row in rows
    )
    return {
        "name": name,
        "row_count": len(rows),
        "class_distribution": _class_distribution(rows),
        "temporal_boundaries": {
            "created_at_min": created_dates[0] if created_dates else None,
            "created_at_max": created_dates[-1] if created_dates else None,
            "promised_due_min": promised_dates[0] if promised_dates else None,
            "promised_due_max": promised_dates[-1] if promised_dates else None,
            "actual_completion_min": completion_dates[0] if completion_dates else None,
            "actual_completion_max": completion_dates[-1] if completion_dates else None,
        },
    }


def _require_evaluable_partition(name: str, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        raise SplitError(
            f"{name} partition is empty; the supplied cutoffs cannot support evaluation."
        )
    distribution = _class_distribution(rows)
    if distribution["late_count"] == 0 or distribution["on_time_count"] == 0:
        raise SplitError(
            f"{name} partition contains only one class "
            f"(late={distribution['late_count']}, on_time={distribution['on_time_count']}); "
            "both classes are required to support evaluation."
        )


def split_temporal(
    records: Sequence[dict[str, Any]],
    *,
    training_cutoff: str | date,
    validation_cutoff: str | date,
) -> TemporalSplit:
    """Split validated rows into chronological train/validation/test partitions.

    Rules, applied to whole calendar dates:

    * ``train``: ``createdAtDate <= training_cutoff`` **and**
      ``validation.actualCompletionDate <= training_cutoff``. Both the features
      and the observed outcome must exist by the simulated training cutoff.
    * ``validation``: ``training_cutoff < createdAtDate <= validation_cutoff``
      **and** ``validation.actualCompletionDate <= validation_cutoff``. The
      validation cohort is created strictly after training cutoff and its
      outcomes must be observable by the validation cutoff for validation-time
      model selection, calibration and threshold choices.
    * ``test``: ``createdAtDate > validation_cutoff``. Selection depends only on
      creation date; final outcomes may be observed later and are reserved for
      retrospective final evaluation only, never preprocessing fitting, model
      selection, calibration or threshold tuning.
    * ``excluded_unavailable_training_cutoff``: rows created on/before
      ``training_cutoff`` whose outcome completed after it.
    * ``excluded_unavailable_validation_cutoff``: rows created inside the
      validation window whose outcome completed after ``validation_cutoff``.

    Right-censored rows are explicitly reported in the result and report, never
    silently dropped. Same-day creation cohorts cannot straddle
    train/validation/test because cutoffs and comparisons use whole dates. Every
    partition is sorted deterministically by ``(createdAtDate, recordId)``
    ascending. Empty train/validation/test partitions or partitions containing
    only one class raise :class:`SplitError`.
    """
    train_cutoff = _coerce_cutoff(training_cutoff, "training_cutoff")
    val_cutoff = _coerce_cutoff(validation_cutoff, "validation_cutoff")
    if val_cutoff <= train_cutoff:
        raise SplitError("validation_cutoff must be after training_cutoff.")

    validated = _validate_records(records)

    train: list[dict[str, Any]] = []
    validation: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []
    training_censored: list[dict[str, Any]] = []
    validation_censored: list[dict[str, Any]] = []

    for row in validated:
        created = parse_strict_date(row["createdAtDate"], "row.createdAtDate")
        actual = parse_strict_date(
            row["validation"]["actualCompletionDate"],
            "row.validation.actualCompletionDate",
        )
        if created <= train_cutoff:
            if actual <= train_cutoff:
                train.append(row)
            else:
                # Created by the training cutoff but outcome not observable yet.
                training_censored.append(row)
        elif created <= val_cutoff:
            if actual <= val_cutoff:
                validation.append(row)
            else:
                # Created in the validation window but outcome not observable by
                # the validation cutoff, so it cannot be used at validation time.
                validation_censored.append(row)
        else:
            # Test selection is strictly creation-date based. Outcomes are
            # retrospective final-evaluation facts only.
            test.append(row)

    def deterministic_order(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], ...]:
        return tuple(sorted(rows, key=lambda row: (row["createdAtDate"], row["recordId"])))

    train_rows = deterministic_order(train)
    validation_rows = deterministic_order(validation)
    test_rows = deterministic_order(test)
    training_censored_rows = deterministic_order(training_censored)
    validation_censored_rows = deterministic_order(validation_censored)
    excluded_rows = deterministic_order(training_censored + validation_censored)

    _require_evaluable_partition("train", train_rows)
    _require_evaluable_partition("validation", validation_rows)
    _require_evaluable_partition("test", test_rows)

    report = {
        "strategy": "temporal_creation_cutoff_with_outcome_availability",
        "tie_break": "ascending (createdAtDate, recordId)",
        "cutoffs": {
            "training_cutoff": train_cutoff.isoformat(),
            "validation_cutoff": val_cutoff.isoformat(),
        },
        "rules": {
            "train": (
                "createdAtDate <= training_cutoff AND "
                "validation.actualCompletionDate <= training_cutoff"
            ),
            "validation": (
                "training_cutoff < createdAtDate <= validation_cutoff AND "
                "validation.actualCompletionDate <= validation_cutoff"
            ),
            "test": "createdAtDate > validation_cutoff",
            "excluded_unavailable_training_cutoff": (
                "createdAtDate <= training_cutoff AND "
                "validation.actualCompletionDate > training_cutoff"
            ),
            "excluded_unavailable_validation_cutoff": (
                "training_cutoff < createdAtDate <= validation_cutoff AND "
                "validation.actualCompletionDate > validation_cutoff"
            ),
        },
        "evaluation_policy": {
            "preprocessing_fit": (
                "train partition only; never fit preprocessing on validation or test"
            ),
            "validation": (
                "outcome observable by validation_cutoff; may be used for model "
                "selection, calibration and threshold selection after training"
            ),
            "test": (
                "created strictly after validation_cutoff; final outcomes are for "
                "retrospective final evaluation only and must never be used for "
                "preprocessing fitting, model selection, calibration or threshold tuning"
            ),
        },
        "partitions": {
            "train": _partition_summary("train", train_rows),
            "validation": _partition_summary("validation", validation_rows),
            "test": _partition_summary("test", test_rows),
            "excluded_unavailable": _partition_summary(
                "excluded_unavailable", excluded_rows
            ),
        },
        "right_censored": {
            "training_cutoff": {
                "cutoff": train_cutoff.isoformat(),
                "status": "right_censored",
                "reason": (
                    "created by training_cutoff but actualCompletionDate is after "
                    "training_cutoff"
                ),
                "summary": _partition_summary(
                    "excluded_unavailable_training_cutoff",
                    training_censored_rows,
                ),
            },
            "validation_cutoff": {
                "cutoff": val_cutoff.isoformat(),
                "status": "right_censored",
                "reason": (
                    "created in validation window but actualCompletionDate is after "
                    "validation_cutoff"
                ),
                "summary": _partition_summary(
                    "excluded_unavailable_validation_cutoff",
                    validation_censored_rows,
                ),
            },
        },
        "limitations": list(LIMITATIONS),
    }

    return TemporalSplit(
        train=train_rows,
        validation=validation_rows,
        test=test_rows,
        excluded_unavailable=excluded_rows,
        excluded_unavailable_training_cutoff=training_censored_rows,
        excluded_unavailable_validation_cutoff=validation_censored_rows,
        report=report,
    )


__all__ = [
    "LIMITATIONS",
    "SplitError",
    "TemporalSplit",
    "split_temporal",
]
