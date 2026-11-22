# FP32 backward 002 — next prospective decision

2026-11-22. Engineering NO-GO_HARNESS_LOGGING; primitive PARTIAL.
See [report](FOUNDATION_FP32_BACKWARD_002.md). One GPU campaign consumed;
no retries or use of leftover budget. Old A002/001 sources, claims, caches and
raw evidence remain immutable. BF16 and full A/B qualification remain blocked.

A concrete CPU-only repair is available in
`tools/foundation_eventlog_repair_proposal.py`; it is NOT bound into frozen002.
Eight CPU regressions reproduce the exact duplicate-path error and cover the
actual worker end-to-end with CPU mocks. No kernel conclusion follows from mocks.

For a separately authorized new version:

1. Create a fresh protocol/claim/branch; bind the new logger explicitly in new
   runtime orchestration. Preserve old source, math, beta ranges, fixture bytes,
   two CPU oracles and all tolerances. Do not patch official dependencies/kernels.
2. Run actual-worker CPU integration including witness save, both beta regimes,
   both repeats, all six gradients and timing-output serialization. Run Torch CPU
   tests and fork-supervisor tests in separate fresh processes; retain all earlier
   failures/warnings. Investigate isolated historical alarm failures separately.
3. Recheck cache provenance and original hashes; completed reviewed binaries only.
   Recompute memory estimate including autotuner flush, live tensors, workspace,
   allocator and reserve. Same 512 MiB / 1024 MiB / 300 s; no automatic extension.
4. Freeze exact source/config hashes and receive independent PASS_PRE_RUN for
   this version. Authorization for002 has been consumed; a new GPU campaign needs
   separate explicit authorization. No GPU action is included in this proposal.
5. In that new campaign only: CUDA-first intake, FP32 chunk gradients versus both
   oracles, finite/nonzero/repeat checks, full memory snapshots, then 2 warmups
   and 5 timing repeats. Stop on first blocker, separate telemetry from compute.

A/B models, BF16, optimizer/training/cloud/push are not authorized by this plan.
