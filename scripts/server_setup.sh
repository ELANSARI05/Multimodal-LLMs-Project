#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"

echo "[setup] using python: ${PYTHON_BIN}"
echo "[setup] creating virtualenv at: ${VENV_DIR}"

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"

python -m pip install --upgrade pip setuptools wheel
python -m pip install -e .

echo "[setup] done"
echo "[setup] activate with: source ${VENV_DIR}/bin/activate"
