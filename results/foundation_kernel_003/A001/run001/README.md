# A001 run001 — PARTIAL, pre-worker observation timeout

Frozen code/amendment/review:d0fabeffccde5d23a59fc4433324dc004fe6d224.
One attempted campaign,2.165812110s total. First `nvidia-smi` hit the frozen1s
timeout; measured whole call1.609547184s. Full traceback/partial raw fields in
parent.jsonl. Planned final external device and thermal observations succeeded.
**Worker never started. No CUDA/SDPA/FLA/JIT/kernel/gradient/timing execution.**

Sources/config/data hashes and software versions:metadata.json. Separate
WORKER_SUMMARY/events/stdout/stderr/witness files do not exist because execution
stopped before worker creation; they were not deleted or lost.
WATCHDOG.json and SUMMARY.json retain PARTIAL/allruntimeNOT_TESTED.
RAW_SHA256.json covers the original records and exclusive campaign claim.
CPU_AUDIT.json / INDEPENDENT_RAW_REVIEW.json check retention/chronology/hashes,
not GPU correctness. No optimizer steps/training or retry in this task.

CPU-only replay:

```bash
.venv/bin/python tools/audit_foundation_kernel003_a001.py
.venv/bin/python -m pytest -q tests/test_audit_foundation_kernel003_a001.py
```

Original campaign command (do not rerun; persistent claim rejects retries):

```bash
.venv/bin/python tools/foundation_kernel003_a001.py run --output results/foundation_kernel_003/A001/run001
```

External NVIDIA finalfree5920MiB,total6141MiB,used0MiB;driver591.62,RTX4050UUID
462b4d1e-8acd-8721-7759-470ae5e4bc33. GPU51C,SM1755MHz,mem7000MHz,power11.18W
instantaneous. CUDA bytes/allocated/reserved/peaks and kernel/compile times not
measured. External reported integer MiB are not exact CUDA accounting.

[Report](../../../../research/FOUNDATION_KERNEL_GATE_003_A001.md) and
[next proposal](../../../../research/FOUNDATION_KERNEL_NEXT_STEPS_A001.md).
