# FP32 BACKWARD003 evidence

Source freeze8e547fa; independent approval/executionaf08adc; raw freeze68d6750.
[Report](../../research/FOUNDATION_FP32_BACKWARD_003.md).

- `CAMPAIGN_CLAIM.json`: consumed single claim, never delete/replay.
- `RAW_SHA256.json`:19 immutable run/claim/outer-launch files.
- `run001/`: exact journal, native CUDA observations, compiler returns, stdout/
  stderr, parent/supervisor summaries and one journaled forward witness.
- `LAUNCH_*`: outer281.18s/exit2, not a completed backward result.
- `preparation/`: frozen CPU-only full-worker mocks, fault tests, alarm risk
  counterexample, dependency/cache/source/device preflight. GPU-like mock values
  explicitly marked CPU_MOCK_NOT_GPU and never qualify real kernels.
- `CPU_RAW_AUDIT.json`, `INDEPENDENT_RAW_REVIEW.json`, `MEASUREMENTS.json`:
  independent CPU evidence fidelity/forward recomputation, no GPU replay.
- `EVIDENCE_STATUS.json`: derived scoped interpretation; raw summary unchanged.
- `POST_CACHE_INVENTORY.json`: read-only inventory, no automatic reuse approval.
- `FINAL_PRESERVATION.json`: protected/source/raw/old-cache checks.
- `CPU_AUDIT_WARNINGS.json`, `POST_AUDIT_INTERPRETER_ERROR_001.json`: CPU-only
  audit limitations/error retained separately from GPU work-deadline failure.

Backward entered but did not return. Zero GPU gradients/timing cells, final memory
absent. Logger forward path works; whole primitive remains PARTIAL/BF16NOT_TESTED.
No retry/training/optimizer/Gate004/cloud/push.

CPU audit only:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B tools/audit_foundation_fp32_backward003.py
```
