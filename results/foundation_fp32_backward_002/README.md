# FP32 BACKWARD002 evidence

One campaign, source132a8bb3 / approvald34b3e3 / immutable rawa5ed971.
[Report](../../research/FOUNDATION_FP32_BACKWARD_002.md).

- `CAMPAIGN_CLAIM.json`: consumed unique claim; do not delete/replay.
- `RAW_SHA256.json`: 20 unchanged launch/run files, including first traceback.
- `run001/`: exact event logs, native CUDA intake, compiler/cache traces,
  stdout/stderr, summaries and one unjournaled forward tensor.
- `LAUNCH_*`: exact outer capture and20.02s exit2.
- `CPU_RAW_AUDIT.json`: raw-fidelity PASS, not numerical backward PASS.
- `UNJOURNALED_FORWARD_AUDIT.json`: post-freeze CPU forensics, no journal backfill.
- `EVIDENCE_STATUS.json`: scoped scientific interpretation; MEMORYPARTIAL.
- `INDEPENDENT_RAW_REVIEW.json`: preservation and chronology review.
- `CPU_REPAIR_REVIEW.json`: independent CPU-only proposal review, no GPU approval.
- `preparation/`: frozen dependency/cache/preflight reviews and test logs, including
  retained negative full-suite results. CPU mock GO/timing values are plumbing only.

CUDA intake/cache reuse PASS; backward/gradients/timing NOT_TESTED, BF16NOT_TESTED.
First blocker: duplicate `path` argument in inherited Python logger before
backward. No CUDA OOM/JIT/numerical failure established. No retry or push.
