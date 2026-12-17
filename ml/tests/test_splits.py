"""Temporal splitting tests for P4.1b.

The rows are explicitly synthetic records constructed only to exercise date
boundaries, outcome availability and deterministic ordering. They are not real
DealBridge data and are never used to train a model.
"""

from __future__ import annotations

import copy
from datetime import date, timedelta
import json
from pathlib import Path
import sys

import pytest

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from dealbridge_ml.schema import level_for_score  # noqa: E402
from dealbridge_ml.splits import (  # noqa: E402
    LIMITATIONS,
    SplitError,
    TemporalSplit,
    split_temporal,
)

TRAIN_CUTOFF = "2026-03-31"
VALIDATION_CUTOFF = "2026-06-30"


def rid(number: int) -> str:
    return f"{number:016x}"


def make_record(
    record_id: str,
    created_at: str,
    promised_due: str,
    actual_completion: str,
    *,
    score: int = 0,
) -> dict:
    """Build a schema-valid synthetic row with internally consistent features."""
    created = date.fromisoformat(created_at)
    promised = date.fromisoformat(promised_due)
    actual = date.fromisoformat(actual_completion)
    delay = max(0, (actual - promised).days)
    is_late = delay > 0
    return {
        "schemaVersion": "dealbridge-training-dataset-v1",
        "recordId": record_id,
        "createdAtDate": created.isoformat(),
        "promisedDueDate": promised.isoformat(),
        "validation": {
            "actualCompletionDate": actual.isoformat(),
            "delayDurationDays": delay,
            "outcome": "delayed" if is_late else "fulfilled",
        },
        "features": {
            "leadTimeDays": (promised - created).days,
            "dueWeekday": (promised.weekday() + 1) % 7,
            "dueDayOfMonth": promised.day,
            "dueIsMonthEnd": (promised + timedelta(days=1)).month != promised.month,
            "category": "feature",
            "titleLength": 12,
            "descriptionLength": 24,
            "descriptionWordCount": 4,
            "hasAcceptanceCriteria": True,
            "acceptanceCriteriaLength": 8,
            "obligationCount": 0,
            "obligationTotalLength": 0,
            "phase1ScoreAtCreation": score,
            "phase1LevelAtCreation": level_for_score(score),
            "phase1FactorCountAtCreation": 0,
        },
        "label": {"isLate": is_late},
    }


def base_records() -> list[dict]:
    return [
        # Training cohort (created <= 2026-03-31, completed <= 2026-03-31).
        make_record(rid(1), "2026-01-05", "2026-01-20", "2026-01-20"),  # on time
        make_record(rid(2), "2026-01-05", "2026-02-01", "2026-02-05"),  # late, same day
        make_record(rid(3), "2026-02-01", "2026-02-10", "2026-02-12"),  # late
        # Created before training cutoff but outcome unavailable until after it.
        make_record(rid(4), "2026-03-15", "2026-03-20", "2026-04-10"),
        # Validation cohort (created after training cutoff, <= validation cutoff).
        make_record(rid(5), "2026-04-10", "2026-04-20", "2026-04-19"),  # on time
        make_record(rid(6), "2026-04-10", "2026-05-15", "2026-05-20"),  # late, same day
        make_record(rid(7), "2026-05-05", "2026-05-25", "2026-05-25"),  # on time
        # Test cohort (created after validation cutoff).
        make_record(rid(8), "2026-07-05", "2026-07-10", "2026-07-10"),  # on time
        make_record(rid(9), "2026-08-05", "2026-08-10", "2026-08-15"),  # late
    ]


def ids(rows) -> list[str]:
    return [row["recordId"] for row in rows]


def do_split(records=None) -> TemporalSplit:
    return split_temporal(
        base_records() if records is None else records,
        training_cutoff=TRAIN_CUTOFF,
        validation_cutoff=VALIDATION_CUTOFF,
    )


def test_temporal_split_partitions_counts_boundaries_and_report():
    result = do_split()
    assert isinstance(result, TemporalSplit)
    assert ids(result.train) == [rid(1), rid(2), rid(3)]
    assert ids(result.validation) == [rid(5), rid(6), rid(7)]
    assert ids(result.test) == [rid(8), rid(9)]
    assert ids(result.excluded_unavailable) == [rid(4)]

    report = result.report
    assert report["strategy"] == "temporal_creation_cutoff_with_outcome_availability"
    assert report["tie_break"] == "ascending (createdAtDate, recordId)"
    assert report["cutoffs"] == {
        "training_cutoff": TRAIN_CUTOFF,
        "validation_cutoff": VALIDATION_CUTOFF,
    }
    assert report["limitations"] == list(LIMITATIONS)

    partitions = report["partitions"]
    train = partitions["train"]
    assert train["row_count"] == 3
    assert train["class_distribution"] == {
        "count": 3,
        "late_count": 2,
        "on_time_count": 1,
        "late_prevalence": pytest.approx(2 / 3),
    }
    assert train["temporal_boundaries"] == {
        "created_at_min": "2026-01-05",
        "created_at_max": "2026-02-01",
        "promised_due_min": "2026-01-20",
        "promised_due_max": "2026-02-10",
        "actual_completion_min": "2026-01-20",
        "actual_completion_max": "2026-02-12",
    }

    validation = partitions["validation"]
    assert validation["row_count"] == 3
    assert validation["class_distribution"]["late_count"] == 1
    assert validation["class_distribution"]["on_time_count"] == 2
    assert validation["class_distribution"]["late_prevalence"] == pytest.approx(1 / 3)
    assert validation["temporal_boundaries"]["created_at_min"] == "2026-04-10"
    assert validation["temporal_boundaries"]["created_at_max"] == "2026-05-05"
    assert validation["temporal_boundaries"]["actual_completion_max"] == "2026-05-25"

    test = partitions["test"]
    assert test["row_count"] == 2
    assert test["class_distribution"]["late_count"] == 1
    assert test["class_distribution"]["on_time_count"] == 1
    assert test["class_distribution"]["late_prevalence"] == pytest.approx(0.5)
    assert test["temporal_boundaries"]["created_at_min"] == "2026-07-05"
    assert test["temporal_boundaries"]["created_at_max"] == "2026-08-05"

    excluded = partitions["excluded_unavailable"]
    assert excluded["row_count"] == 1
    assert excluded["class_distribution"]["late_count"] == 1
    assert excluded["class_distribution"]["on_time_count"] == 0
    assert excluded["temporal_boundaries"]["actual_completion_min"] == "2026-04-10"

    # Base records only have a training-cutoff right-censored row.
    assert ids(result.excluded_unavailable_training_cutoff) == [rid(4)]
    assert ids(result.excluded_unavailable_validation_cutoff) == []
    right_censored = report["right_censored"]
    assert right_censored["training_cutoff"]["cutoff"] == TRAIN_CUTOFF
    assert right_censored["training_cutoff"]["status"] == "right_censored"
    assert right_censored["training_cutoff"]["summary"]["row_count"] == 1
    assert right_censored["validation_cutoff"]["cutoff"] == VALIDATION_CUTOFF
    assert right_censored["validation_cutoff"]["status"] == "right_censored"
    assert right_censored["validation_cutoff"]["summary"]["row_count"] == 0

    assert "validation.actualCompletionDate <= validation_cutoff" in report["rules"]["validation"]
    assert "retrospective final evaluation only" in report["evaluation_policy"]["test"]
    assert "never" in report["evaluation_policy"]["test"]
    assert report["evaluation_policy"]["preprocessing_fit"].startswith("train partition only")

    # The audit report is plain JSON-serializable data.
    assert json.loads(json.dumps(report)) == report


def test_training_outcomes_are_known_by_cutoff_and_validation_test_never_enter_training():
    result = do_split()
    assert all(
        row["validation"]["actualCompletionDate"] <= TRAIN_CUTOFF
        for row in result.train
    )
    assert all(
        TRAIN_CUTOFF < row["createdAtDate"] <= VALIDATION_CUTOFF
        for row in result.validation
    )
    assert all(
        row["validation"]["actualCompletionDate"] <= VALIDATION_CUTOFF
        for row in result.validation
    )
    assert all(
        row["createdAtDate"] > TRAIN_CUTOFF for row in result.test
    )
    assert all(
        row["createdAtDate"] > VALIDATION_CUTOFF for row in result.test
    )
    train_ids = set(ids(result.train))
    assert train_ids.isdisjoint(ids(result.validation))
    assert train_ids.isdisjoint(ids(result.test))
    assert set(ids(result.validation)).isdisjoint(ids(result.test))

    # The excluded row was created by the cutoff but its outcome was not known.
    excluded = result.excluded_unavailable[0]
    assert excluded["createdAtDate"] <= TRAIN_CUTOFF
    assert excluded["validation"]["actualCompletionDate"] > TRAIN_CUTOFF
    assert excluded["recordId"] not in train_ids

    # Test outcomes are retrospective and may be observed after validation cutoff,
    # while still remaining outside train/validation.
    assert all(
        row["validation"]["actualCompletionDate"] > VALIDATION_CUTOFF
        for row in result.test
    )


def test_same_creation_date_group_is_not_split_across_partitions():
    records = base_records()
    result = do_split(records)
    partition_by_id = {}
    for name, rows in (
        ("train", result.train),
        ("validation", result.validation),
        ("test", result.test),
    ):
        for row in rows:
            partition_by_id[row["recordId"]] = name

    grouped_dates: dict[str, set[str]] = {}
    for row in records:
        record_id = row["recordId"]
        if record_id not in partition_by_id:
            continue
        grouped_dates.setdefault(row["createdAtDate"], set()).add(
            partition_by_id[record_id]
        )
    # The two same-day training rows and two same-day validation rows stay together.
    assert grouped_dates["2026-01-05"] == {"train"}
    assert grouped_dates["2026-04-10"] == {"validation"}
    for partitions in grouped_dates.values():
        assert len(partitions) == 1


def test_deterministic_tie_breaking_and_repeated_runs_are_order_independent():
    records = base_records()
    first = do_split(records)
    second = do_split(records)
    assert ids(first.train) == ids(second.train)
    assert ids(first.validation) == ids(second.validation)
    assert ids(first.test) == ids(second.test)
    assert first.report == second.report

    # Reverse input order and also put same-creation-date id 2 before id 1.
    manually_reordered = [copy.deepcopy(records[index]) for index in [8, 6, 1, 0, 4, 3, 2, 5, 7]]
    reordered = do_split(manually_reordered)
    # Same creation date 2026-01-05 rows must still sort by recordId ascending.
    assert ids(reordered.train) == [rid(1), rid(2), rid(3)]
    assert ids(reordered.validation) == [rid(5), rid(6), rid(7)]
    assert ids(reordered.test) == [rid(8), rid(9)]
    assert ids(reordered.excluded_unavailable) == [rid(4)]
    assert reordered.report == first.report


def test_cutoff_boundaries_use_whole_days_and_report_both_right_censored_cutoffs():
    records = [
        # Training cutoff day 2026-03-31, outcome observed on the cutoff day.
        make_record(rid(21), "2026-03-31", "2026-03-31", "2026-03-31"),  # on time
        make_record(rid(22), "2026-03-31", "2026-03-20", "2026-03-31"),  # late
        # Created on training cutoff day but outcome after it -> training-censored.
        make_record(rid(23), "2026-03-31", "2026-03-25", "2026-04-05"),
        # Validation window boundaries: 2026-04-01 through 2026-06-30 inclusive,
        # and outcomes must be observed on/before validation cutoff.
        make_record(rid(24), "2026-04-01", "2026-04-10", "2026-04-10"),  # on time
        make_record(rid(25), "2026-06-30", "2026-06-20", "2026-06-30"),  # late, == cutoff
        # Created on validation cutoff day but outcome after it -> validation-censored.
        make_record(rid(28), "2026-06-30", "2026-06-29", "2026-07-02"),
        # Test starts 2026-07-01; outcomes are retrospective final-evaluation facts.
        make_record(rid(26), "2026-07-01", "2026-07-10", "2026-07-10"),  # on time
        make_record(rid(27), "2026-07-01", "2026-07-02", "2026-07-06"),  # late
    ]
    result = split_temporal(
        records,
        training_cutoff=date(2026, 3, 31),
        validation_cutoff=date(2026, 6, 30),
    )
    assert ids(result.train) == [rid(21), rid(22)]
    assert ids(result.validation) == [rid(24), rid(25)]
    assert ids(result.test) == [rid(26), rid(27)]
    assert ids(result.excluded_unavailable_training_cutoff) == [rid(23)]
    assert ids(result.excluded_unavailable_validation_cutoff) == [rid(28)]
    assert ids(result.excluded_unavailable) == [rid(23), rid(28)]
    assert result.report["cutoffs"] == {
        "training_cutoff": "2026-03-31",
        "validation_cutoff": "2026-06-30",
    }
    assert result.report["right_censored"]["training_cutoff"]["summary"]["row_count"] == 1
    assert result.report["right_censored"]["validation_cutoff"]["summary"]["row_count"] == 1


def test_validation_outcome_after_validation_cutoff_is_right_censored_for_validation():
    records = base_records() + [
        # Created in validation window, but outcome only happens after validation cutoff.
        make_record(rid(10), "2026-06-15", "2026-06-20", "2026-07-05"),
        # Created exactly on validation cutoff, but outcome happens the next day.
        make_record(rid(11), "2026-06-30", "2026-06-29", "2026-07-01"),
    ]
    result = do_split(records)

    # Neither late-completing validation-window row enters validation or test.
    assert ids(result.validation) == [rid(5), rid(6), rid(7)]
    assert ids(result.train) == [rid(1), rid(2), rid(3)]
    assert ids(result.test) == [rid(8), rid(9)]
    assert ids(result.excluded_unavailable_validation_cutoff) == [rid(10), rid(11)]
    assert ids(result.excluded_unavailable_training_cutoff) == [rid(4)]
    assert ids(result.excluded_unavailable) == [rid(4), rid(10), rid(11)]

    for row in result.excluded_unavailable_validation_cutoff:
        assert TRAIN_CUTOFF < row["createdAtDate"] <= VALIDATION_CUTOFF
        assert row["validation"]["actualCompletionDate"] > VALIDATION_CUTOFF

    report = result.report
    validation_censored = report["right_censored"]["validation_cutoff"]
    assert validation_censored["cutoff"] == VALIDATION_CUTOFF
    assert validation_censored["status"] == "right_censored"
    assert "validation_cutoff" in validation_censored["reason"]
    summary = validation_censored["summary"]
    assert summary["row_count"] == 2
    assert summary["class_distribution"]["late_count"] == 2
    assert summary["class_distribution"]["on_time_count"] == 0
    assert summary["temporal_boundaries"]["created_at_min"] == "2026-06-15"
    assert summary["temporal_boundaries"]["created_at_max"] == "2026-06-30"
    assert summary["temporal_boundaries"]["actual_completion_min"] == "2026-07-01"
    assert summary["temporal_boundaries"]["actual_completion_max"] == "2026-07-05"
    assert report["partitions"]["excluded_unavailable"]["row_count"] == 3


def test_test_rows_use_creation_cutoff_and_allow_retrospective_outcomes():
    records = base_records() + [
        # Created after validation cutoff; final outcome is much later and is
        # valid for retrospective final test evaluation only.
        make_record(rid(12), "2026-07-01", "2026-07-02", "2026-12-31"),
    ]
    result = do_split(records)
    assert ids(result.test) == [rid(12), rid(8), rid(9)]
    retrospective = next(row for row in result.test if row["recordId"] == rid(12))
    assert retrospective["createdAtDate"] == "2026-07-01"
    assert retrospective["validation"]["actualCompletionDate"] == "2026-12-31"
    assert retrospective["validation"]["actualCompletionDate"] > VALIDATION_CUTOFF
    assert retrospective["recordId"] not in ids(result.validation)
    assert retrospective["recordId"] not in ids(result.excluded_unavailable)

    report = result.report
    assert report["rules"]["test"] == "createdAtDate > validation_cutoff"
    assert "created strictly after validation_cutoff" in report["evaluation_policy"]["test"]
    assert "retrospective final evaluation only" in report["evaluation_policy"]["test"]
    for forbidden_use in (
        "preprocessing fitting",
        "model selection",
        "calibration",
        "threshold tuning",
    ):
        assert forbidden_use in report["evaluation_policy"]["test"]
    assert "model selection, calibration and threshold selection" in (
        report["evaluation_policy"]["validation"]
    )
    assert report["evaluation_policy"]["preprocessing_fit"].startswith("train partition only")


def test_impossible_completion_before_creation_is_rejected_by_split():
    row = copy.deepcopy(base_records()[0])
    row["validation"]["actualCompletionDate"] = "2025-12-31"
    with pytest.raises(SplitError, match="cannot be before"):
        do_split([row])


def test_empty_or_single_class_partitions_fail_explicitly():
    records = base_records()

    with pytest.raises(SplitError, match="test partition is empty"):
        do_split([row for row in records if row["recordId"] not in {rid(8), rid(9)}])

    # Validation becomes all on-time when the only late validation row is removed.
    with pytest.raises(SplitError, match="validation partition contains only one class"):
        do_split([row for row in records if row["recordId"] != rid(6)])

    # Test becomes all on-time when the only late test row is removed.
    with pytest.raises(SplitError, match="test partition contains only one class"):
        do_split([row for row in records if row["recordId"] != rid(9)])

    # Training becomes all on-time when both late training rows are removed.
    with pytest.raises(SplitError, match="train partition contains only one class"):
        do_split(
            [
                row
                for row in records
                if row["recordId"] not in {rid(2), rid(3)}
            ]
        )

    with pytest.raises(SplitError, match="empty dataset"):
        split_temporal(
            [],
            training_cutoff=TRAIN_CUTOFF,
            validation_cutoff=VALIDATION_CUTOFF,
        )


def test_invalid_cutoffs_rows_and_inputs_raise_split_errors():
    records = base_records()

    with pytest.raises(SplitError, match="after training_cutoff"):
        split_temporal(
            records,
            training_cutoff="2026-06-30",
            validation_cutoff="2026-06-30",
        )
    with pytest.raises(SplitError, match="after training_cutoff"):
        split_temporal(
            records,
            training_cutoff="2026-06-30",
            validation_cutoff="2026-01-01",
        )
    with pytest.raises(SplitError, match="real calendar date"):
        split_temporal(
            records,
            training_cutoff="2026-02-30",
            validation_cutoff=VALIDATION_CUTOFF,
        )
    with pytest.raises(SplitError, match="YYYY-MM-DD"):
        split_temporal(
            records,
            training_cutoff=TRAIN_CUTOFF,
            validation_cutoff="2026-6-30",
        )
    with pytest.raises(SplitError, match="YYYY-MM-DD"):
        split_temporal(
            records,
            training_cutoff=TRAIN_CUTOFF,
            validation_cutoff=20260630,
        )

    invalid_row = copy.deepcopy(records[0])
    invalid_row["features"]["titleLength"] = -1
    with pytest.raises(SplitError, match="record 1"):
        do_split([invalid_row])

    with pytest.raises(SplitError, match="duplicate recordId"):
        do_split([records[0], copy.deepcopy(records[0])])

    for bad_input in (None, "not records", {"row": records[0]}):
        with pytest.raises(SplitError):
            split_temporal(
                bad_input,
                training_cutoff=TRAIN_CUTOFF,
                validation_cutoff=VALIDATION_CUTOFF,
            )


def test_limitations_explicitly_state_historical_information_gaps():
    report = do_split().report
    text = " ".join(report["limitations"]).lower()
    assert "day-granular" in text
    assert "survivorship" in text
    assert "validation_cutoff" in text
    assert "retrospective" in text
    assert "not a leakage-proof reconstruction" in text
