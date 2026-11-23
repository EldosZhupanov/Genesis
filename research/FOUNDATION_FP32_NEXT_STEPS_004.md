# FP32 JIT cache audit004 — next decision

2026-11-23. **GO_DESIGN_ONLY; GPU execution not authorized by this audit.**
[Audit](FOUNDATION_FP32_JIT_CACHE_AUDIT_004.md),
[resource model](../results/foundation_fp32_jit_cache_audit_004/run002/RESOURCE_ESTIMATE.json).

67 complete groups (11new),469 correct private003 child paths; original caches
and frozen003 history remain unchanged. Four WY configurations complete, two
expected missing; four REVERSE=True scalar-cumsum candidates expected. Incomplete
IR is excluded. Complete CUBIN is not correct backward or completed autotuning.
FP32 gradients NOT_TESTED; final memory/timing unknown; BF16 NOT_TESTED.

1. Present the owner with the300s NOT_JUSTIFIED result and a **proposed600s** whole
   ceiling, unchanged512MiB additional allocated/1024MiB free, original full FP32
   scope. Scenarios85.749/208.761/569.597s are assumptions, not completion bounds.
   No automatic extension or run; new explicit owner authorization required.
2. Only after authorization, prepare a new prospective ID/protocol/claim and
   private-copy cache. Verify all per-hash complete groups and exact autotune
   keys; relocate child paths only in the new copy. Do not alter originals or
   deduplicate distinct lookup hashes by matching CUBIN bytes.
3. Retain exact fixture/source hashes, beta ranges, FP32 loss/tolerances/six
   gradients/two CPU oracles/two repeats. Validate full-worker logging and native
   thread/owned-process supervisor with CPU mocks; freeze proposed work570s /
   cleanup590s /whole600s deadlines including startup. Independent source-bound
   PASS_PRE_RUN required for the actual new version, not inherited from004.
4. If authorized/reviewed: one bounded CUDA-first campaign, stop at first blocker;
   save hashes, cache misses/hits/compiled configurations, all gradient witnesses,
   lifetime allocated/reserved/native free before assertions, and timing only
   after correctness. Distinguish compilation from launch and steady latency.
5. Even a future FP32 PASS leaves a separate BF16 qualification. Full A/B models,
   Gate004, pretraining, optimizer/cloud work and push remain unapproved.

This file is a prospective proposal. No claims were consumed, no cache was copied,
and no GPU operation was attempted in004.
