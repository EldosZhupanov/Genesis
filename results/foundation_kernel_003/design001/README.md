# Static preflight stop — design001

Source/protocol freeze: 765b8e71681ee92159aeab836e021dccd2eeef9e

No GPU run. `SUMMARY.json` separates qualification failure from NOT_TESTED
CUDA execution. `static_memory_evidence.json` captures installed source excerpts
and SHA256; `metadata.json` identifies frozen source/data and software.
`verification.json` retains CPU checks; `INCIDENT_001.json` and original legacy
CPU unit-test result retain the two unintended CPU optimizer steps.

CPU-only replay from the frozen commit (same installed dependencies):

```bash
.venv/bin/python tools/audit_foundation_kernel003.py
.venv/bin/python -m pytest -q tests/test_foundation_kernel003.py
```

See ../../../research/FOUNDATION_KERNEL_GATE_003.md and
../../../research/FOUNDATION_KERNEL_NEXT_STEPS.md. No actual GPU timing,
peak-memory, compilation or kernel correctness result is present.
