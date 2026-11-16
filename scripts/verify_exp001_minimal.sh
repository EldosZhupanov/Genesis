#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python -m pytest -q tests/test_lab.py experiments/EXP-001/test_exp001_minimal.py
.venv/bin/python tools/audit_antigravity.py >/dev/null
echo "ALL_GATES_PASSED: GL0 + audit_antigravity + EXP-001 minimal tests"
