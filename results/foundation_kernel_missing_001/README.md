# FOUNDATION-KERNEL-MISSING-001 — design-only evidence

No new GPU campaign or claim. Read the
[report](../../research/FOUNDATION_KERNEL_MISSING_STAGES_001.md) and
[frozen protocol](../../experiments/FOUNDATION-KERNEL-MISSING-001/PROTOCOL.md).
A002 raw/cache/checkpoints are unchanged. New GPU metric fields are NOT_TESTED.

Safe CPU-only replay from the canonical repository:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B tools/foundation_kernel_missing001.py preflight
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m pytest -q tests/test_foundation_kernel_missing001.py tests/test_foundation_kernel003_a002.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B tools/audit_foundation_kernel003_a002.py
```

Only inspect/preflight modes exist; no run/worker entrypoint or implicit GPU test
collection. CPU_TESTS_001 retains28PASS/1FAIL; CPU_TESTS_002 retains30PASS3.54s.
DESCENDANT_OBSERVATION records a separate single CPU process-cleanup observation.
Do not replace any log or reinterpret CPU oracle PASS as GPU qualification.
