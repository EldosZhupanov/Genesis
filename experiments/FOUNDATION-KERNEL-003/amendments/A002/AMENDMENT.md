# FOUNDATION-KERNEL-003 A002 — prospective observation/supervisor amendment

2026-11-22. User authorizes exactly one new campaign after environment recovery,
CPU preflight and independent source-bound PASS_PRE_RUN. A001 remains PARTIAL.
Canonical branch research/foundation-kernel-gate-003-a002 preserves all original
A001 dirty work in commits291f079/3bf5c7a, descended from source freeze d0fabef.
No reset, data rewrite, alternate repository or push. Earlier temporary A002
copies/intakes from conversation are absent in this execution environment; they
are not evidence of a GPU campaign. No canonical A002 claim existed at preparation.

## Unchanged contract

Incorporate immutable original PROTOCOL.md/CONFIG.json and A001 AMENDMENT.md,
CONFIG.json, CPU fixtures, source review and tolerances. All A001 config values
are equal in A002 except experiment identity and new external_query_timeout_s=3.
Only planned measurement change: external NVIDIA per-query allowance1→3seconds.
Orchestration changes are required to cover startup, cleanup and final records.

Additional PyTorch lifetime peak<=536870912bytes, remaining CUDAfree>=1073741824
bytes at existing observation boundaries; total campaign<=300s. Same Torch,
Triton, FLA0.6.0 Git413ad2c655ece57b94bc9ddc51fdbd43cf09d984 and audited wheels.
No FLA kernel/model/architecture/math changes; no package/driver update, training,
optimizer, automatic retry, alternative backend, extra seed or Gate004 execution.
Largest inherited static estimate407392256bytes=388.51953125MiB includes mandatory
256MiB Triton L2 flush,128MiB allowance and4739072bytes live/modelled workspace.
Actual peak remains unknown until measured. Reserved and cudaMemGetInfo remain
separate. Allocated cap is not total device memory; same CUDA headroom and allocator
fraction constraints from A001. No tolerances calibrated against new GPU results.

## Supervisor

Canonical new entrypoint tools/foundation_kernel003_a002.py. Reuses frozen A001
worker with an explicit settings adapter; numerical implementation byte-identical.
Parent imports stdlib only. Torch/FLA/Triton import happens only in owned child.
Whole monotonic clock starts before initial observations and child creation.
SIGALRM is armed before fork/exec. External executable startup is in an already
registered owned child, eliminating Popen's parent error-pipe startup wait.
Block SIGALRM only across fork+PID registration, restore mask before logging,
sleep/wait/exec. Child creates its own session, resets timer/signal mask and execs.
No threads at fork. Linux/WSL-specific; OS scheduling/uninterruptible syscalls
cannot be given a hard real-time guarantee by Python. Observed elapsed time must
still satisfy the actual300s gate; no post-hoc tolerance/budget extension.

waitid(WNOWAIT) pins the leader PID until group cleanup/reap, so PID reuse cannot
redirect cleanup. TERM immediately followed by KILL only owned PID/group, including pre-setsid window;
no global pkill. Worker cooperative270s; parent work cutoff280s; owned worker
cleanup deadline288s. Each3s external allowance reserves100ms for group cleanup
(shortened proportionally in CPU tests). Initial/during observations clip to work
cutoff; two final observations can use remaining time up to absolute298s, with
cleanup inside their own allowances. Final observations remain mandatory after
failure; they are planned cleanup telemetry, not retries of the GPU pipeline.
Output reads are included in each complete observation allowance.
No new worker after a failure. A persistent exclusive CAMPAIGN_CLAIM prevents
another run under A002 even into a different output directory.

First error is durable and cannot be replaced by cleanup/final observation error.
Existing scientific NO-GO dominates later PARTIAL. Missing worker/external error
alone is instrument PARTIAL, never GPU incompatibility/OOM. A terminal SIGALRM guard at299.95s kills only registered owned processes, writes
a preopened emergency journal and exits124 directly; it cannot be swallowed by
exception handling. Parent keeps an absolute timer armed through worker summary
parsing, atomic fsynced watch/summary writes
and final stdout; finish elapsed includes finish logging. Whole elapsed is checked
again before final classification. Parent source/config/review must be committed
and Git clean before claiming. Exact sources protected by SHA256 and preserved
file manifest, including all old reports/checkpoints/raw evidence except3live docs.

## Mathematical matrix and timing

Same32cases B1/H2/KV32,T16/64/128/256, FP32/BF16, zero/nonzeroh0 and beta(0,1)/(0,2).
Same qkv/input quantization, g=logalpha, precomputedbeta, scale1,K-by-V state,
CPUscan/independent triangular solver fixtures, elementwise tolerances and relative
gradientL2 limits. Same four chunk-backward cases q/k/v/g/beta/h0; recurrent is
inference-only. Canonical recurrence D=alpha*M; M=D+beta*k*(v-k^T*D)^T; o=q^T*M.
No sequential Python GPU replacement. Stage order: CUDA bytes/allocation→SDPA→
FP32recurrent/continuation→chunk/oracles→gradients→BF16→timing. First blocking
public call fails immediately; save raw witnesses before assertions. Two warmups,
five repeats; compiler events separate from cold invocation/autotuning and steady
execution. Same memory observations at intake/operator/gradient/final boundaries.
Telemetry before/during(~5s)/after; no energy or architectural speed claim.

## Preflight, results, status

Explicit CPU tests only; no legacy auto-collection of GPU/optimizer tests.
Preflight validates same wheel hashes/RECORD/extracted bytes/installed versions,
all protected files, config equality and inherited memory estimate. Source-bound
independent PASS_PRE_RUN required before campaign; review is not GPU PASS.

Result root results/foundation_kernel_003/A002/run001 with metadata, stdout/stderr,
parent/worker/compiler journals, all witnesses, WATCHDOG/SUMMARY and checksums.
No overwrite/resume/retry. Parent SUMMARY is conditional on zero parent exit and
empty HARD_DEADLINE journal. A124exit/emergency marker overrides any earlierGO
snapshot toPARTIAL, preserving an earlier scientificNO-GO. The post-run CPU audit
must reconcile process exit/marker before publishing final qualification.
All component statuses PASS/FAIL/NOT_TESTED as supported
by actual evidence; overallGO requires complete unchanged matrix/timing/memory,
NO-GO observed scientific runtime failure, PARTIAL interruption/instrument failure.
Distinguish memory-intake error, external query, JIT, explicit unsupported hardware,
numerical mismatch and CUDA OOM; no inferred incompatibility from timeout.
CPU audits can recompute saved witnesses; they do not authorize GPU rerun.
AtGO only draft Gate004, otherwise preserve error and propose narrow next step.

CPU: `.venv/bin/python tools/foundation_kernel003_a002.py preflight`.
Only after frozen independent review, one authorized execution:
`.venv/bin/python tools/foundation_kernel003_a002.py run --output results/foundation_kernel_003/A002/run001`.
