"""Dataset loader/summary tests for P4.1a.

All data used here is the explicitly synthetic validator fixture or temporary
files derived from it. Nothing is used to train a model.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys

import pytest

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from dealbridge_ml.dataset import (  # noqa: E402
    DatasetValidationError,
    dataset_sha256,
    load_dataset,
    main,
    summarize_dataset,
    validate_dataset_rows,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "valid_synthetic_dataset.jsonl"
FIXTURE_LINES = FIXTURE.read_text(encoding="utf-8").splitlines()


def fixture_rows():
    return [json.loads(line) for line in FIXTURE_LINES]


def write_lines(tmp_path, lines, name="dataset.jsonl"):
    path = tmp_path / name
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def test_fixture_is_explicitly_synthetic_and_loads():
    assert FIXTURE.parent.name == "fixtures"
    assert "synthetic" in FIXTURE.name
    rows = load_dataset(FIXTURE)
    assert len(rows) == 5
    assert [row["recordId"] for row in rows] == [
        "12fa2b16a8f764f7",
        "d3298364b0a430e7",
        "32497ce2374881e4",
        "cdb85c462becc656",
        "4020d103a77c7d9c",
    ]


def test_summary_counts_are_exact_and_provenance_is_sha256_of_file_bytes():
    rows = load_dataset(FIXTURE)
    expected_sha = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
    assert dataset_sha256(FIXTURE) == expected_sha
    summary = summarize_dataset(rows, dataset_sha256=expected_sha)

    assert summary.schema_version == "dealbridge-training-dataset-v1"
    assert summary.record_count == 5
    assert summary.labelled_late == 3
    assert summary.labelled_on_time == 2
    assert summary.late_prevalence == pytest.approx(3 / 5)
    assert summary.dataset_sha256 == expected_sha
    assert len(summary.dataset_sha256) == 64
    payload = summary.to_dict()
    assert payload["record_count"] == 5
    assert payload["late_prevalence"] == pytest.approx(0.6)


def test_sha256_matches_direct_hash(tmp_path):
    path = tmp_path / "bytes.jsonl"
    payload = b"not even json; provenance is over exact bytes\n"
    path.write_bytes(payload)
    assert dataset_sha256(path) == hashlib.sha256(payload).hexdigest()


def test_validate_dataset_rows_accepts_valid_rows_and_preserves_order():
    rows = fixture_rows()
    validated = validate_dataset_rows(rows)
    assert [row["recordId"] for row in validated] == [row["recordId"] for row in rows]


@pytest.mark.parametrize("rows", [[], "", b"", {}, 42, None])
def test_validate_dataset_rows_rejects_empty_or_non_sequence_inputs(rows):
    with pytest.raises(DatasetValidationError):
        validate_dataset_rows(rows)


def test_validate_dataset_rows_rejects_duplicate_record_ids():
    rows = fixture_rows()
    duplicate = copy.deepcopy(rows[0])
    with pytest.raises(DatasetValidationError, match="duplicate recordId"):
        validate_dataset_rows([rows[0], duplicate])


def test_validate_dataset_rows_rejects_schema_invalid_entries():
    row = fixture_rows()[0]
    row["schemaVersion"] = "dealbridge-training-dataset-v2"
    with pytest.raises(DatasetValidationError, match="schemaVersion") as excinfo:
        validate_dataset_rows([row])
    assert excinfo.value.line_number is None


def test_load_dataset_rejects_duplicate_record_ids_with_line_number(tmp_path):
    path = write_lines(tmp_path, [FIXTURE_LINES[0], FIXTURE_LINES[0]])
    with pytest.raises(DatasetValidationError, match="duplicate recordId") as excinfo:
        load_dataset(path)
    assert excinfo.value.line_number == 2
    assert "line 2" in str(excinfo.value)
    assert "first seen on line 1" in str(excinfo.value)


def test_load_dataset_rejects_malformed_json_with_line_number(tmp_path):
    path = write_lines(tmp_path, [FIXTURE_LINES[0], "{not valid json"])
    with pytest.raises(DatasetValidationError, match="invalid JSON") as excinfo:
        load_dataset(path)
    assert excinfo.value.line_number == 2
    assert "line 2" in str(excinfo.value)


def test_load_dataset_rejects_schema_invalid_row_with_line_number(tmp_path):
    row = fixture_rows()[0]
    row["features"]["titleLength"] = -1
    path = write_lines(tmp_path, [FIXTURE_LINES[0], json.dumps(row)])
    with pytest.raises(DatasetValidationError, match="titleLength") as excinfo:
        load_dataset(path)
    assert excinfo.value.line_number == 2
    assert "line 2" in str(excinfo.value)


@pytest.mark.parametrize("lines", [[], ["   "], [""]])
def test_load_dataset_rejects_empty_or_blank_files(tmp_path, lines):
    path = write_lines(tmp_path, lines)
    with pytest.raises(DatasetValidationError):
        load_dataset(path)


def test_load_dataset_rejects_blank_line_between_records(tmp_path):
    path = tmp_path / "blank-line.jsonl"
    path.write_text(FIXTURE_LINES[0] + "\n\n" + FIXTURE_LINES[1] + "\n", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="blank lines") as excinfo:
        load_dataset(path)
    assert excinfo.value.line_number == 2


def test_load_dataset_rejects_trailing_blank_line(tmp_path):
    path = tmp_path / "trailing-blank.jsonl"
    path.write_text(FIXTURE_LINES[0] + "\n\n", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="blank lines") as excinfo:
        load_dataset(path)
    assert excinfo.value.line_number == 2


def test_load_dataset_accepts_crlf_line_endings(tmp_path):
    path = tmp_path / "crlf.jsonl"
    path.write_bytes(("\r\n".join(FIXTURE_LINES) + "\r\n").encode("utf-8"))
    rows = load_dataset(path)
    assert len(rows) == 5


def test_load_dataset_rejects_non_object_json_line(tmp_path):
    path = write_lines(tmp_path, ["[]"])
    with pytest.raises(DatasetValidationError, match="JSON object") as excinfo:
        load_dataset(path)
    assert excinfo.value.line_number == 1


def test_load_dataset_rejects_duplicate_json_keys(tmp_path):
    row = fixture_rows()[0]
    serialized = json.dumps(row, separators=(",", ":"))
    assert serialized.endswith("}")
    duplicated = serialized[:-1] + ',"label":{"isLate":false}}'
    path = write_lines(tmp_path, [duplicated])
    with pytest.raises(DatasetValidationError, match="duplicate JSON object key") as excinfo:
        load_dataset(path)
    assert excinfo.value.line_number == 1


def test_load_dataset_rejects_duplicate_nested_json_keys(tmp_path):
    row = fixture_rows()[0]
    serialized = json.dumps(row, separators=(",", ":"))
    duplicated = serialized.replace(
        '"features":{', '"features":{"titleLength":34,', 1
    )
    assert duplicated != serialized
    path = write_lines(tmp_path, [duplicated])
    with pytest.raises(DatasetValidationError, match="duplicate JSON object key") as excinfo:
        load_dataset(path)
    assert excinfo.value.line_number == 1


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_load_dataset_rejects_nonstandard_json_constants(tmp_path, constant):
    row = fixture_rows()[0]
    serialized = json.dumps(row, separators=(",", ":"))
    mutated = serialized.replace('"delayDurationDays":0', f'"delayDurationDays":{constant}', 1)
    assert mutated != serialized
    path = write_lines(tmp_path, [mutated])
    with pytest.raises(DatasetValidationError, match="non-standard JSON numeric constant"):
        load_dataset(path)


def test_load_dataset_rejects_invalid_utf8(tmp_path):
    path = tmp_path / "invalid-utf8.jsonl"
    path.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(DatasetValidationError, match="UTF-8"):
        load_dataset(path)


def test_load_dataset_rejects_missing_file(tmp_path):
    with pytest.raises(DatasetValidationError, match="could not read dataset"):
        load_dataset(tmp_path / "missing.jsonl")


def test_load_dataset_rejects_wrong_schema_version_from_file(tmp_path):
    row = fixture_rows()[0]
    row["schemaVersion"] = "dealbridge-training-dataset-v2"
    path = write_lines(tmp_path, [json.dumps(row)])
    with pytest.raises(DatasetValidationError, match="schemaVersion") as excinfo:
        load_dataset(path)
    assert excinfo.value.line_number == 1


def test_cli_prints_json_summary(capsys):
    exit_code = main([str(FIXTURE)])
    assert exit_code == 0
    output = json.loads(capsys.readouterr().out)
    assert output["schema_version"] == "dealbridge-training-dataset-v1"
    assert output["record_count"] == 5
    assert output["labelled_late"] == 3
    assert output["labelled_on_time"] == 2
    assert output["late_prevalence"] == pytest.approx(0.6)
    assert output["dataset_sha256"] == dataset_sha256(FIXTURE)


def test_cli_exits_nonzero_and_reports_line_on_invalid_file(tmp_path, capsys):
    path = write_lines(tmp_path, [FIXTURE_LINES[0], "not json"])
    with pytest.raises(SystemExit) as excinfo:
        main([str(path)])
    assert excinfo.value.code == 2
    assert "line 2" in capsys.readouterr().err
