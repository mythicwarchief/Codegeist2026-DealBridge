"""Strict JSONL loader, duplicate check and summary for P4 training data.

This is offline tooling only. It reads an exported dataset from disk, validates
every row through :mod:`dealbridge_ml.schema`, rejects duplicate record ids and
produces a small provenance summary. It never writes to Forge storage and has
no Forge dependencies.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from .schema import SchemaValidationError, validate_record


class DatasetValidationError(ValueError):
    """Raised when a JSONL dataset cannot be parsed or validated."""

    def __init__(self, message: str, line_number: int | None = None) -> None:
        super().__init__(message)
        self.line_number = line_number


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _reject_nonstandard_json_constant(token: str) -> Any:
    # Python's json module accepts NaN/Infinity by default; standard JSON does
    # not and these values would also violate the strict numeric contract.
    raise ValueError(f"non-standard JSON numeric constant {token!r}")


def _parse_json_line(line: str, line_number: int) -> Any:
    try:
        return json.loads(
            line,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_nonstandard_json_constant,
        )
    except (json.JSONDecodeError, ValueError) as error:
        raise DatasetValidationError(
            f"line {line_number}: invalid JSON: {error}", line_number=line_number
        ) from error


def validate_dataset_rows(rows: Iterable[Any]) -> list[dict[str, Any]]:
    """Validate an in-memory sequence of decoded rows and reject duplicates.

    Empty input is rejected: a dataset without records cannot be summarized or
    used as evidence of readiness. The input order is preserved.
    """
    if isinstance(rows, (str, bytes, dict)) or not isinstance(rows, Iterable):
        raise DatasetValidationError("dataset rows must be a sequence of objects.")

    records: list[dict[str, Any]] = []
    seen_record_ids: dict[str, int] = {}

    for index, row in enumerate(rows, start=1):
        try:
            validated = validate_record(row)
        except SchemaValidationError as error:
            raise DatasetValidationError(
                f"record {index}: {error}", line_number=None
            ) from error

        record_id = validated["recordId"]
        if record_id in seen_record_ids:
            raise DatasetValidationError(
                f"record {index}: duplicate recordId {record_id} "
                f"(first seen at record {seen_record_ids[record_id]}).",
                line_number=None,
            )
        seen_record_ids[record_id] = index
        records.append(validated)

    if not records:
        raise DatasetValidationError("dataset contains no records.")
    return records


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    """Read and strictly validate a UTF-8 JSONL dataset.

    Blank lines, malformed JSON, duplicate JSON keys, non-standard numeric
    constants, schema violations and duplicate ``recordId`` values are all
    rejected with the offending line number where available.
    """
    dataset_path = Path(path)
    try:
        raw = dataset_path.read_bytes()
    except OSError as error:
        raise DatasetValidationError(f"could not read dataset {str(dataset_path)!r}: {error}") from error

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise DatasetValidationError(
            f"dataset {str(dataset_path)!r} is not valid UTF-8: {error}"
        ) from error

    lines = text.splitlines()
    if not lines:
        raise DatasetValidationError("dataset is empty.")

    records: list[dict[str, Any]] = []
    seen_record_ids: dict[str, int] = {}

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            raise DatasetValidationError(
                f"line {line_number}: blank lines are not allowed.",
                line_number=line_number,
            )

        decoded = _parse_json_line(line, line_number)
        try:
            validated = validate_record(decoded)
        except SchemaValidationError as error:
            raise DatasetValidationError(
                f"line {line_number}: {error}", line_number=line_number
            ) from error

        record_id = validated["recordId"]
        if record_id in seen_record_ids:
            raise DatasetValidationError(
                f"line {line_number}: duplicate recordId {record_id} "
                f"(first seen on line {seen_record_ids[record_id]}).",
                line_number=line_number,
            )
        seen_record_ids[record_id] = line_number
        records.append(validated)

    return records


def dataset_sha256(path: str | Path) -> str:
    """Return the SHA-256 of the exact dataset file bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class DatasetSummary:
    """Counts over the validated binary training population.

    The fixture and any dataset must not be interpreted as model performance.
    """

    schema_version: str
    record_count: int
    labelled_late: int
    labelled_on_time: int
    late_prevalence: float
    dataset_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_dataset(
    records: Sequence[dict[str, Any]],
    *,
    dataset_sha256: str | None = None,
) -> DatasetSummary:
    """Validate rows and return label counts plus late-delivery prevalence."""
    validated = validate_dataset_rows(records)
    late = sum(1 for row in validated if row["label"]["isLate"] is True)
    on_time = len(validated) - late
    prevalence = late / len(validated)
    schema_versions = {row["schemaVersion"] for row in validated}
    if len(schema_versions) != 1:
        raise DatasetValidationError("dataset contains mixed schemaVersion values.")
    return DatasetSummary(
        schema_version=next(iter(schema_versions)),
        record_count=len(validated),
        labelled_late=late,
        labelled_on_time=on_time,
        late_prevalence=prevalence,
        dataset_sha256=dataset_sha256,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: validate a dataset and print its JSON summary."""
    parser = argparse.ArgumentParser(
        description="Strictly validate a DealBridge P4 JSONL training dataset."
    )
    parser.add_argument("dataset", help="Path to the JSONL dataset file.")
    args = parser.parse_args(argv)

    try:
        records = load_dataset(args.dataset)
        summary = summarize_dataset(
            records, dataset_sha256=dataset_sha256(args.dataset)
        )
    except DatasetValidationError as error:
        parser.exit(2, f"dataset validation failed: {error}\n")
    print(json.dumps(summary.to_dict(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through CLI tests
    raise SystemExit(main())
