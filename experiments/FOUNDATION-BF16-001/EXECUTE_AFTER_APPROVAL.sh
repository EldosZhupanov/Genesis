#!/usr/bin/env bash
set -euo pipefail
# NOT authorization. Never invoke during CPU-only preparation.
if [ "$#" -ne 1 ]; then
  echo 'usage: EXECUTE_AFTER_APPROVAL.sh /absolute/external/owner_authorization.json' >&2
  exit 64
fi
cd /home/eldos/genesis_lab
export PYTHONDONTWRITEBYTECODE=1
exec .venv/bin/python -B tools/foundation_bf16_001.py run \
  --authorization "$1" --output results/foundation_bf16_001/run001
