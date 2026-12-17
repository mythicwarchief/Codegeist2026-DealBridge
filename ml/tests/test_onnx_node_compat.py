"""Tests for P4.1e Node.js ONNX Runtime compatibility verification.

The integration tests use the isolated Node workspace in
``ml/node-runtime-compat`` (its own ``node_modules``, never the Forge app's)
and only deterministic synthetic models generated into a system temporary
directory. They are skipped when Node.js 24 or the isolated workspace
dependencies are not installed on the test host.

Negative tests intentionally tamper with the temporary bundle manifest to prove
that the Node verifier rejects contract, metadata and prediction-reference
mismatches instead of silently passing.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pytest

ML_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ML_ROOT.parent
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

# The harness depends on the pinned offline export stack. Skip the module when
# that environment is unavailable, matching ml/tests/test_export.py.
pytest.importorskip("onnx", reason="ONNX compatibility tests require the pinned export environment")
pytest.importorskip("onnxruntime", reason="ONNX compatibility tests require onnxruntime 1.24.3")

from tools import onnx_node_compat as compat  # noqa: E402

NODE_WORKSPACE = ML_ROOT / "node-runtime-compat"
VERIFY_SCRIPT = NODE_WORKSPACE / "verify.mjs"
NODE_EXECUTABLE = shutil.which("node")
NODE_DEPS_INSTALLED = (
    NODE_WORKSPACE / "node_modules" / "onnxruntime-node" / "package.json"
).is_file()
NODE_24_AVAILABLE = bool(
    NODE_EXECUTABLE
    and NODE_DEPS_INSTALLED
    and os.environ.get("DEALBRIDGE_SKIP_NODE_INTEGRATION") != "1"
)

node_integration = pytest.mark.skipif(
    not NODE_24_AVAILABLE,
    reason=(
        "Node.js and the isolated ml/node-runtime-compat dependencies are required; "
        "run 'npm ci --prefix ml/node-runtime-compat' first"
    ),
)


def _run_node_verify(bundle_dir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [NODE_EXECUTABLE, str(VERIFY_SCRIPT), "--bundle", str(bundle_dir)],
        cwd=str(NODE_WORKSPACE),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env={**os.environ, "NO_COLOR": "1"},
    )


def test_dependency_is_pinned_in_isolated_workspace_only() -> None:
    workspace_package = json.loads(
        (NODE_WORKSPACE / "package.json").read_text(encoding="utf-8")
    )
    assert workspace_package["private"] is True
    assert workspace_package["dependencies"] == {"onnxruntime-node": "1.24.3"}
    assert workspace_package["engines"]["node"] == ">=24 <25"

    lock = json.loads(
        (NODE_WORKSPACE / "package-lock.json").read_text(encoding="utf-8")
    )
    assert lock["packages"][""]["dependencies"] == {"onnxruntime-node": "1.24.3"}
    assert lock["packages"]["node_modules/onnxruntime-node"]["version"] == "1.24.3"
    assert lock["packages"]["node_modules/onnxruntime-common"]["version"] == "1.24.3"

    # The Forge production app must not gain a direct ONNX Runtime dependency.
    root_package = json.loads(
        (REPO_ROOT / "package.json").read_text(encoding="utf-8")
    )
    assert "onnxruntime-node" not in root_package.get("dependencies", {})
    assert "onnxruntime-node" not in root_package.get("devDependencies", {})
    # The Phase 3 candidate directory is a gitignored local build artifact and
    # may not exist in a clean CI checkout; check it when present.
    phase3_package_path = (
        REPO_ROOT / "phase3-arm64-package" / "function" / "package.json"
    )
    if phase3_package_path.is_file():
        phase3_package = json.loads(phase3_package_path.read_text(encoding="utf-8"))
        assert "onnxruntime-node" not in phase3_package.get("dependencies", {})
        assert "onnxruntime-node" not in phase3_package.get("devDependencies", {})


def _repository_onnx_artifacts() -> set[Path]:
    """Return .onnx files in ml/ excluding installed dependency directories."""
    results: set[Path] = set()
    for path in ML_ROOT.rglob("*.onnx"):
        relative_parts = path.relative_to(ML_ROOT).parts
        if any(
            part == "node_modules" or part.startswith(".venv")
            for part in relative_parts[:-1]
        ):
            continue
        results.add(path)
    return results


def test_encode_matrix_is_exact_little_endian_float32() -> None:
    import numpy as np

    matrix = np.arange(6, dtype=np.float32).reshape(3, 2) / 7.0
    encoded = compat._encode_matrix(matrix)
    assert encoded["rows"] == 3
    assert encoded["columns"] == 2
    raw = base64.b64decode(encoded["featuresBase64"])
    assert raw == matrix.astype("<f4", copy=False).tobytes(order="C")
    decoded = np.frombuffer(raw, dtype="<f4").reshape(3, 2)
    assert np.array_equal(decoded, matrix)


def test_run_compatibility_suite_rejects_missing_workspace(tmp_path: Path) -> None:
    with pytest.raises(compat.OnnxNodeCompatError, match="Node verifier not found"):
        compat.run_compatibility_suite(tmp_path / "missing-workspace")

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "verify.mjs").write_text("// placeholder", encoding="utf-8")
    with pytest.raises(compat.OnnxNodeCompatError, match="npm ci --prefix"):
        compat.run_compatibility_suite(workspace)


@pytest.fixture(scope="module")
def compatibility_report() -> dict:
    """Run the full suite once; the bundle is deleted before it returns."""
    if not NODE_24_AVAILABLE:
        pytest.skip("Node.js isolated workspace is not available")
    return compat.run_compatibility_suite(NODE_WORKSPACE)


@node_integration
def test_full_python_node_parity_for_all_model_families(
    compatibility_report: dict,
) -> None:
    report = compatibility_report
    assert report["format"] == compat.REPORT_FORMAT
    assert report["allChecksPassed"] is True
    assert report["modelFamilies"] == [
        "logistic_regression",
        "random_forest",
        "xgboost",
    ]

    contract = report["contract"]
    assert contract["input"] == {
        "name": "features",
        "type": "float32",
        "rank": 2,
        "shape": [None, 22],
    }
    assert contract["outputs"] == [
        {"name": "label", "type": "int64", "rank": 1, "shape": [None]},
        {"name": "probabilities", "type": "float32", "rank": 2, "shape": [None, 2]},
    ]
    assert contract["positiveClassIndex"] == 1
    assert contract["emptyBatch"] == {
        "supported": True,
        "labelShape": [0],
        "probabilitiesShape": [0, 2],
    }
    assert contract["probabilityAtol"] == compat.PROBABILITY_ATOL
    assert contract["rowSumAtol"] == compat.ROW_SUM_ATOL
    assert contract["toleranceJustification"]

    assert report["python"]["onnxruntimeVersion"] == "1.24.3"
    runtime = report["node"]
    assert runtime["nodeVersion"].startswith("v24.")
    assert runtime["runtimePackage"]["name"] == "onnxruntime-node"
    assert runtime["runtimePackage"]["version"] == "1.24.3"
    assert runtime["runtimePackage"]["isolatedFromForgeWorkspace"] is True
    native = runtime["native"]
    assert native["architectureVerified"] is True
    assert native["binding"]["architecture"] == runtime["architecture"]
    assert native["runtimeLibrary"]["architecture"] == runtime["architecture"]
    # The binding and shared library must be genuine binaries of the host
    # platform, verified from their headers rather than process.arch alone.
    expected_format = {"win32": "PE", "linux": "ELF", "darwin": "Mach-O"}[
        runtime["platform"]
    ]
    assert native["binding"]["format"] == expected_format
    assert native["runtimeLibrary"]["format"] == expected_format

    for model_name in report["modelFamilies"]:
        model = report["models"][model_name]
        assert model["export"]["mainOpset"] == 21
        assert model["export"]["mlOpset"] == 1
        assert model["export"]["irVersion"] <= 13
        assert model["pythonOrt"]["empty"] == {
            "supported": True,
            "labelShape": [0],
            "probabilitiesShape": [0, 2],
        }
        node = model["node"]
        assert node["sha256"] == model["sha256"]
        assert node["contract"]["inputs"] == [
            {
                "name": "features",
                "isTensor": True,
                "type": "float32",
                "rank": 2,
                "shape": [None, 22],
            }
        ]
        output_contract = {entry["name"]: entry for entry in node["contract"]["outputs"]}
        assert output_contract["label"]["type"] == "int64"
        assert output_contract["label"]["shape"] == [None]
        assert output_contract["probabilities"]["type"] == "float32"
        assert output_contract["probabilities"]["shape"] == [None, 2]

        assert node["multi"]["rows"] == 48
        assert node["multi"]["labelDims"] == [48]
        assert node["multi"]["probabilitiesDims"] == [48, 2]
        assert node["single"]["rows"] == 1
        assert node["single"]["labelDims"] == [1]
        assert node["single"]["probabilitiesDims"] == [1, 2]

        for case_name in ("multi", "single"):
            case = node[case_name]
            assert case["labelParityVsPythonOrt"] is True
            assert case["labelParityVsSklearn"] is True
            assert case["labelsMatchArgmax"] is True
            assert case["probabilitiesFinite"] is True
            assert case["positiveClassColumn1Match"] is True
            assert case["maxAbsDiffVsSklearn"] <= compat.PROBABILITY_ATOL
            assert case["maxRowSumError"] <= compat.ROW_SUM_ATOL
            # Cross-runtime probabilities must agree within the documented
            # float32 tolerance, not necessarily bit-for-bit.
            assert case["maxAbsDiffVsPythonOrt"] <= compat.PROBABILITY_ATOL
            python_parity = model["pythonOrt"]["parity"][case_name]
            assert python_parity["labelParityVsSklearn"] is True
            assert python_parity["labelsMatchArgmax"] is True
            assert python_parity["positiveClassColumn1Match"] is True
            assert python_parity["maxAbsDiffVsSklearn"] <= compat.PROBABILITY_ATOL
            assert python_parity["maxRowSumError"] <= compat.ROW_SUM_ATOL

        assert node["single"]["matchesMultiFirstRowMaxAbsDiff"] <= compat.PROBABILITY_ATOL

        assert node["empty"] == {
            "supported": True,
            "labelShape": [0],
            "probabilitiesShape": [0, 2],
            "matchesPythonOrt": True,
        }
        invalid_cases = {entry["case"]: entry for entry in node["invalidInputs"]}
        assert set(invalid_cases) == {case["case"] for case in compat.INVALID_INPUT_CASES}
        for expected_case in compat.INVALID_INPUT_CASES:
            actual = invalid_cases[expected_case["case"]]
            assert actual["dims"] == expected_case["dims"]
            assert actual["rejected"] is True
            assert (
                expected_case["expectedMessageSubstring"].lower()
                in actual["message"].lower()
            )


@node_integration
def test_temporary_bundle_is_removed_and_no_onnx_is_left_in_repo() -> None:
    temp_root = Path(tempfile.gettempdir())
    before_bundles = set(temp_root.glob("dealbridge-onnx-node-compat-*"))
    before_onnx = _repository_onnx_artifacts()

    report = compat.run_compatibility_suite(NODE_WORKSPACE)
    assert report["temporaryBundle"]["removedAfterRun"] is True

    after_bundles = set(temp_root.glob("dealbridge-onnx-node-compat-*"))
    assert after_bundles == before_bundles
    after_onnx = _repository_onnx_artifacts()
    assert after_onnx == before_onnx
    assert not (ML_ROOT / "runs").exists() or not any(
        (ML_ROOT / "runs").rglob("*.onnx")
    )


@node_integration
def test_node_verifier_rejects_tampered_contract_and_references(
    tmp_path: Path,
) -> None:
    manifest, _python_metrics, _python_runtime = compat._build_bundle(tmp_path)
    manifest_path = tmp_path / "manifest.json"

    def run_with_manifest() -> subprocess.CompletedProcess[str]:
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        return _run_node_verify(tmp_path)

    # Baseline bundle passes before tampering.
    baseline = run_with_manifest()
    assert baseline.returncode == 0, baseline.stderr

    # 1) Contract output dtype mismatch must stop verification.
    original_type = manifest["contract"]["outputs"][0]["type"]
    manifest["contract"]["outputs"][0]["type"] = "float32"
    result = run_with_manifest()
    assert result.returncode != 0
    combined = result.stderr + result.stdout
    assert "Expected output" in combined and "int64" in combined
    manifest["contract"]["outputs"][0]["type"] = original_type

    # 2) A prediction-reference label mismatch must stop verification.
    reference = manifest["models"]["logistic_regression"]["pythonOrt"]["multi"]
    reference["labels"][0] = 1 - reference["labels"][0]
    result = run_with_manifest()
    assert result.returncode != 0
    combined = result.stderr + result.stdout
    assert "labels differ from Python ONNX Runtime" in combined

    # 3) A probability reference outside tolerance must stop verification.
    reference["labels"][0] = 1 - reference["labels"][0]  # restore labels
    reference["probabilities"][0][0] += 0.5
    result = run_with_manifest()
    assert result.returncode != 0
    combined = result.stderr + result.stdout
    assert "exceeds tolerance" in combined

    # 4) An ONNX file whose bytes do not match the manifest must be rejected.
    reference["probabilities"][0][0] -= 0.5  # restore probabilities
    model_path = tmp_path / manifest["models"]["random_forest"]["file"]
    original_bytes = model_path.read_bytes()
    model_path.write_bytes(original_bytes + b"\x00")
    result = run_with_manifest()
    assert result.returncode != 0
    combined = result.stderr + result.stdout
    assert "SHA-256" in combined
    model_path.write_bytes(original_bytes)
