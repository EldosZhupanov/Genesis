# FP32 BACKWARD005 — preparation and future execution contract

No GPU campaign has been authorized or consumed in this preparation.
CONFIG.execution_authorized is permanently false; separate external owner
approval plus source-bound PRE_RUN_REVIEW.json are required for any execution.
[Protocol](PROTOCOL.md) governs mathematics, tolerances, deadlines and stops.

Canonical005 runtime: `tools/foundation_fp32_backward005.py`.
Unchanged001 numerical worker and003 logger are reused through in-process path
binding; old files are never patched.005 owns600s reconciliation, prefix-aware
supervision, all-owned590s cleanup and a shared fault-tested finalizer.

CPU checks, in separate fresh processes (CUDA_VISIBLE_DEVICES must stay empty):

```bash
CUDA_VISIBLE_DEVICES='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 \
 .venv/bin/python -B -m pytest -q tests/test_foundation_fp32_supervisor005.py
CUDA_VISIBLE_DEVICES='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 \
 .venv/bin/python -B -m pytest -q tests/test_foundation_fp32_worker005.py
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
 .venv/bin/python -B tools/prepare_foundation_fp32_backward005.py preflight
PYTHONDONTWRITEBYTECODE=1 \
 .venv/bin/python -B tools/audit_foundation_fp32_backward005_preparation.py
```

The seed command has already copied545files into a new private cache; do not
repeat it. It refuses an existing cache directory. Original003549files remain
unchanged. No partial/helper artifact was copied. The CPU mock entrypoint and
its timing measurements are labelled CPU_MOCK_NOT_GPU and cannot qualify GDN.

Only AFTER a subsequent explicit owner decision may a new external authorization
JSON be created outside Git/private-cache directories. Required fields:
experiment=FOUNDATION-FP32-BACKWARD-005;decision=AUTHORIZE_ONE_GPU_CAMPAIGN;
execution_manifest_sha256=<exact reviewed manifest hash>;max_campaigns=1;
budget_s=600;work_s=570;cleanup_s=590;max_additional_allocated_bytes=536870912;
min_cuda_free_bytes=1073741824;owner_instruction=<actual subsequent user approval>.
Preparation creates no real authorization JSON or claim. A record is an auditable
owner instruction, not cryptographic identity proof.

Proposed command, **do not run without that separate approval**:

```bash
bash experiments/FOUNDATION-FP32-BACKWARD-005/EXECUTE_AFTER_APPROVAL.sh \
  /absolute/external/owner_authorization.json
```

One canonical run001/claim only. Refuse existing output or claim; never retry or
resume. No BF16, modelsA/B, Gate004, training, optimizer, cloud or push.
