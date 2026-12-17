#!/usr/bin/env bash
# Reproducible Linux ARM64 validation for P4.1e.
#
# Run this script directly on a Linux ARM64 host (or through the separate
# .github/workflows/p41e-onnx-node-arm64.yml CI job). It:
#   1. refuses to run unless the host is Linux aarch64 with Node.js 24;
#   2. runs `npm ci` and the Node unit tests in the isolated workspace
#      ml/node-runtime-compat (never the Forge app dependencies);
#   3. ensures the pinned Python export stack from ml/requirements.txt is
#      available (using ML_COMPAT_PYTHON when set, otherwise creating and
#      cleaning up a temporary Python 3.13 virtual environment);
#   4. runs the synthetic Python/Node compatibility harness with
#      --require-platform linux --require-arch arm64, which also reads the
#      ELF headers of the loaded onnxruntime_binding.node and
#      libonnxruntime.so to prove they are AArch64 binaries.
#
# Usage:
#   bash ml/tools/validate_onnx_node_arm64.sh [--report-file <path>]
#
# Environment:
#   ML_COMPAT_PYTHON  Optional Python 3.13 interpreter that already has the
#                     packages from ml/requirements.txt installed. When unset,
#                     a temporary venv is created and removed automatically.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ML_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE="${ML_DIR}/node-runtime-compat"

if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "aarch64" ]]; then
  echo "error: P4.1e ARM64 validation requires a Linux aarch64 host; got $(uname -s)/$(uname -m)." >&2
  exit 1
fi

if ! command -v node >/dev/null 2>&1; then
  echo "error: Node.js 24 is required but 'node' was not found on PATH." >&2
  exit 1
fi

NODE_MAJOR="$(node -p 'process.versions.node.split(".")[0]')"
if [[ "${NODE_MAJOR}" != "24" ]]; then
  echo "error: Node.js 24 is required; found $(node --version)." >&2
  exit 1
fi
if [[ "$(node -p 'process.platform')" != "linux" || "$(node -p 'process.arch')" != "arm64" ]]; then
  echo "error: Node.js must run as linux/arm64; got $(node -p 'process.platform')/$(node -p 'process.arch')." >&2
  exit 1
fi

echo "== P4.1e Linux ARM64 validation =="
echo "host: $(uname -s) $(uname -m)"
echo "node: $(node --version)"
echo "npm: $(npm --version)"

echo "-- Installing isolated Node workspace dependencies --"
(
  cd "${WORKSPACE}"
  npm ci --no-audit --no-fund
  npm test
)

TEMP_VENV=""
cleanup() {
  if [[ -n "${TEMP_VENV}" && -d "${TEMP_VENV}" ]]; then
    rm -rf "${TEMP_VENV}"
  fi
}
trap cleanup EXIT

if [[ -n "${ML_COMPAT_PYTHON:-}" ]]; then
  PYTHON_BIN="${ML_COMPAT_PYTHON}"
else
  BASE_PYTHON="${PYTHON_BIN:-python3}"
  if ! command -v "${BASE_PYTHON}" >/dev/null 2>&1; then
    echo "error: ${BASE_PYTHON} was not found; install Python 3.13 or set ML_COMPAT_PYTHON." >&2
    exit 1
  fi
  TEMP_VENV="$(mktemp -d "${TMPDIR:-/tmp}/dealbridge-onnx-arm64-venv.XXXXXX")"
  echo "-- Creating temporary Python 3.13 virtual environment --"
  "${BASE_PYTHON}" -m venv "${TEMP_VENV}"
  PYTHON_BIN="${TEMP_VENV}/bin/python"
fi

if ! "${PYTHON_BIN}" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 13) else 1)'; then
  echo "error: P4.1e requires Python 3.13; got $("${PYTHON_BIN}" --version 2>&1)." >&2
  echo "       Set ML_COMPAT_PYTHON to a Python 3.13 environment with ml/requirements.txt installed." >&2
  exit 1
fi
if [[ -n "${TEMP_VENV}" ]]; then
  "${PYTHON_BIN}" -m pip install --disable-pip-version-check -r "${ML_DIR}/requirements.txt"
fi

echo "-- Running Python/Node ONNX Runtime compatibility suite (linux/arm64) --"
"${PYTHON_BIN}" "${SCRIPT_DIR}/onnx_node_compat.py" \
  --require-platform linux \
  --require-arch arm64 \
  "$@"
