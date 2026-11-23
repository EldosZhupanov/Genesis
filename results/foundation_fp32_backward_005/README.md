# FOUNDATION-FP32-BACKWARD-005 CPU preparation evidence

This directory contains CPU preparation only; no GPU run001 or campaign claim.
Every fake-CUDA/FLA event/witness is CPU_MOCK_NOT_GPU. Numerical primitive status
remains PARTIAL; FP32 backward GPU gradients and BF16 remain NOT_TESTED.

`preparation/CPU_PREFLIGHT.json`: CPU FP64 oracles recomputed from the original
fixtures, byte-identical frozen CPU_ORACLES.pt, pinned dependency and545seed checks.

`preparation/CPU_FULL_WORKER_003/`: final-source actual005 entrypoint with all
CUDA/native/FLA paths replaced by CPU mocks, both beta regimes/two repeats/six
gradients/two oracles, nine hash-checked witnesses and four serialized timing cells.
`CPU_FULL_WORKER_001/` and002 are retained from earlier preparation source versions;
they predate final parent-finalizer/Git-preflight changes, not the final source binding.
Likewise earlier numbered test logs remain; the latest final-source results are
identified in CPU_EVIDENCE_SHA256.json and the independent review.

The pre-freeze review found a005parent-finalization defect: finish/read/write
errors could omit summary, and unconditional restore could remove the timer while
owned identities remained. Corrected before freeze/GPU. Tests inject finish-log,
invalid JSON, both snapshot errors and forced cleanup failure. The latter must
end terminal124 while an unrelated process survives; it is not a GPU failure.

The latest numbered PREPARATION_AUDIT JSON checks prior manifests, private-cache
membership/bytes, source-bound003CPUentrypoint and complete oracle/event coverage.
Original003cache and all older claims/results remain unchanged.

Supervisor/fork tests run in fresh stdlib-only parents, separate from Torch CPU
tests. Broader tests/CPU regression excludes the four legacy tiny optimizer tests;
no optimization occurs. An existing historical fork-after-Torch warning is kept
in the broad regression log; it is not proof that old supervisors became thread-safe.
The005parent refuses multiple native threads before timer/fork.

Prospective resource600swhole/570work/590cleanup,512MiBadditionalallocated,
1024MiBnativefree. No measured GPU memory or latency exists for005. The static
385.142MiB estimate and85.749/208.761/569.597s scenarios are conditional, not bounds.

See experiments/FOUNDATION-FP32-BACKWARD-005/README.md and PROTOCOL.md for exact
CPU replay and proposed future execution. Do not rerun a consumed claim.
