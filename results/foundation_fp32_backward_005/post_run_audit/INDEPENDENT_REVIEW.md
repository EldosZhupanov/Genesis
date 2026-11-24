# Independent read-only post-run review

Reviewer: `/root/fp32_005_execution_audit`; delivered 2026-11-24 via agent messages.
Verdict: **PASS**, bound to raw commit `e7ec2af`, raw-map SHA256
`55bb7f721cedc4698c6472791d9266dc6461733b6c33df4602cf0d84fb178598`.
This record transcribes the review findings; it is not a cryptographic reviewer signature.

Manifest SHA256 `1d86253a336d2230ce85f94b1335100ea85a512c1e80ec5c878335d31c209320`
verified. Source5b86069 is ancestor of launchHEAD32c84ace. All325source,
1356historical,545private-seed,549original003cache hashes unchanged. All36rawfiles
and9witnesses verified. Exactly one worker, launch exit0, no retry, no primary
error or compiler_error; authorization pointer/hash matches claim. RTX4050Laptop
SM89 UUID462b4d1e-8acd-8721-7759-470ae5e4bc33; driver API13010/runtime13000,
Torch2.13.0+cu130/Triton3.7.1/FLA0.6.0 recorded. Whole83.631014976s,
outer83.853707509s; owned[]/cleanup_errors[], empty deadline journal.

CPU-only independent FP64 scan and triangular recomputation exactly matches stored
CPU oracles (max difference0). All48GPUgradient/oracle,16output/state and12repeat
gradient comparisons PASS; six gradients finite/nonzero; both repeats bitwise equal.
76comparison/48gradient_norm/4gradient_pass/4forward/4backward events reconcile.
Worstgradient ratio0.310722882259579; relativeL2 .00094667401600557;
maxabs6.712624164764008e-6. Worstforward/state ratio.7749491826421324;
maxabs.0004099004748981949. Original tolerances retained.

19compiler begins/returns:13verifiedseedhits .190099688000373s,
6cold49.89013298300051s, total50.080232671000886s. Each return bound to exact
metadata specialization hash, SM89,Triton3.7.1,CUBIN SHA. Two newWY variants
20.857586055/28.563089709s and four reverse-cumsum .108177100/.121696696/
.112817668/.126765755s. Currentcache73groups/11autotunes/596files; not blanket
reuse approval. CUBIN existence alone does not prove numerical correctness.

Lifetime additionalallocated268750848B(256.30078125MiB); reserved270532608B(258MiB).
21memory snapshots minfree4664066048B(4448MiB); native driver/runtime agree on
intake5318377472B and final4664066048B. This qualifies sampled nativefree plus
allocator lifetimepeak, not continuous device-wide free-memory monitoring.
Four timingcells,2warmup+5repeats each. GPUevent medians unit forward/backward
1.4845759868621826/3.600383996963501ms, negative2.35315203666687/
4.640063762664795ms. Tensor timing matches JSONL, no compilerreturns during saved
samples. These are operator-region times including dispatch/synchronization gaps,
not individual kernel microbenchmarks. Substantial five-sample variability.
57C/SM210MHz/memory6000MHz/power8.38W are post-worker snapshots only.
Telemetry completeness PARTIAL, no energy-efficiency claim.

CUDA_INTAKE/FP32_BACKWARD/GRADIENTS/MEMORY/CACHE_REUSE/LOGGER_INTEGRATION/
SUPERVISOR/STEADY_TIMING PASS. FP32 qualification PASS (runtime label GO).
OVERALL_PRIMITIVE_GATE PARTIAL, BF16 NOT_TESTED. No blocking failure.
No additional campaign/full-model gate authorized. Reviewer performed no GPU/API/
NVIDIA/FLA/Triton import/JIT/compilation/writes. CPU replay finished with CUDA
uninitialized and fla/triton absent. New result auditor and eight negative/positive
CPU controls reviewed without blocking defect.

Post-execution regression note: seven supervisor failures are immutable preparation
tests asserting canonical claim absence; six already correctly reject invalid
approval before failing that postassertion, one stops at its preassertion.
Do not remove the claim, weaken frozen tests, or present the suite as wholly green.

Additional reviewer confirmation: worker005 verify_seed hash validation passes,
strict pre-execution membership fails only due545→596 growth. Combined import
failure confirmed solely Torch already loaded; fresh-process1PASS confirms it.
Retain40forkwarnings; do not infer old supervisor safety. Actual005 single-thread
parent and boundedowned cleanup independently verified. FP32 PASS remains valid.

Final report review: PASS. Gradient table, provenance, timings, sampled memory,
telemetry caveats, all nine CPU failures and BF16/primitive limitations accurately
reported. Reviewer found one new trailing blank line in research_log; removed
without changing old bytes; subsequent git diff --check PASS. No scientific blocker.
