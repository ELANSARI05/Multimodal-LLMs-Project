#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
USE_VENV="${USE_VENV:-1}"
VENV_DIR="${VENV_DIR:-${REPO_ROOT}/.venv}"

cd "${REPO_ROOT}"
echo "[setup] using python: ${PYTHON_BIN}"
echo "[setup] repo root: ${REPO_ROOT}"

if [[ "${USE_VENV}" == "1" ]]; then
  echo "[setup] creating virtualenv at: ${VENV_DIR}"

  if ! "${PYTHON_BIN}" -m venv "${VENV_DIR}"; then
    echo "[setup] virtualenv creation failed"
    echo "[setup] retry with: USE_VENV=0 ./scripts/server_setup.sh"
    exit 1
  fi

  source "${VENV_DIR}/bin/activate"
  PYTHON_BIN="python"
else
  echo "[setup] skipping virtualenv creation and using the current Python environment"
fi

"${PYTHON_BIN}" -m pip install --upgrade pip setuptools wheel
"${PYTHON_BIN}" -m pip install -e .

echo "[setup] done"
if [[ "${USE_VENV}" == "1" ]]; then
  echo "[setup] activate with: source ${VENV_DIR}/bin/activate"
else
  echo "[setup] packages installed into the current environment"
fi
