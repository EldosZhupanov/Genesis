#!/usr/bin/env bash
set -euo pipefail
# This file is a proposed command, not permission. Pass a separately approved
# external authorization JSON; preparation must never invoke this script.
if [ "$#" -ne 1 ]; then
  echo 'usage: EXECUTE_AFTER_APPROVAL.sh /absolute/external/owner_authorization.json' >&2
  exit 64
fi
cd /home/eldos/genesis_lab
export PYTHONDONTWRITEBYTECODE=1
exec .venv/bin/python -B tools/foundation_fp32_backward005.py run \
  --authorization "$1" --output results/foundation_fp32_backward_005/run001
