# FOUNDATION-KERNEL-003 A001 — PARTIAL before worker launch

2026-11-19. **The one authorized campaign ended PARTIAL at the mandatory external
observation. CUDA/GDN compatibility and actual operator memory remain NOT_TESTED.**

The initial `nvidia-smi` command exceeded the frozen1s per-query timeout. Measured
full call wall1.609547184s includes launch/wait/termination/scheduling overhead;
the split between these causes is not measured. The parent stopped before spawning
the GPU worker, as required. Two planned cleanup observations succeeded; there was
no automatic campaign retry or use of the remaining budget for another attempt.

## Prospective scope and preservation

Separate branch research/foundation-kernel-gate-003-a001 from734490c.
[A001 amendment](../experiments/FOUNDATION-KERNEL-003/amendments/A001/AMENDMENT.md),
[configuration](../experiments/FOUNDATION-KERNEL-003/amendments/A001/CONFIG.json),
[pre-run review](../experiments/FOUNDATION-KERNEL-003/amendments/A001/PRE_RUN_REVIEW.json).
Source/config/review freeze: **d0fabeffccde5d23a59fc4433324dc004fe6d224**.
Historical Gate001/Gate003 thresholds, raw evidence, sources/checkpoints and reports
are unchanged:524 protected tracked hashes PASS (except3 explicitly live docs).
No driver/library updates, model training, optimizer steps or push in this task.

Approved budget: additional allocated<=536870912bytes (512MiB), remaining CUDA
free>=1073741824bytes, one whole campaign<=300s. Analytical maximum407392256bytes
(388.51953125MiB) includes the mandatory256MiB autotuner L2-flush tensor,
live inputs/workspaces/adjoints and128MiB declared allowance. Reserved is measured
separately and the design also limits allocator reserved memory conservatively.
This planning result passed; an actual peak or CUDA free-memory result did not
become available. Old Gate003's256MiB design stop remains a separate record.

## Preflight and harness qualification

The same fla-core0.6.0/einops0.8.2 wheel SHA256, every extracted byte and405/31
RECORD entries verified. Torch2.13.0+cu130, Triton3.7.1, numpy2.5.4 fixed.
Same official generic Triton source paths, CPU32fixtures/24gradient tensors,
shapes/dtypes/beta regimes and inherited numeric tolerances. Added prospective
relative-gradient-L2 checks to reject zero gradients that pass absolute tolerance.

Explicit CPU suite:44PASS in7.40s; independent focused17PASS in2.52s. No legacy
CUDA-availability decorator or optimizer tests collected. Tests cover exact-byte
logging before counter errors, shape mismatch, gradient counterexamples, ownership,
real CPU watchdog termination and status priority. A CPU-mocked worker caught a
`path` keyword collision in witness logging; fixed to `witness_path` before freeze.
Earlier CPU failures and corrections retained in CPU_TESTS.json, not hidden.

Independent PASS_PRE_RUN was issued for the exact source hashes before the run.
It approves the instrument, not GPU compatibility. No GPU calls by reviewer.

## What actually happened

[Raw record](../results/foundation_kernel_003/A001/run001/README.md).

| Event | Observation |
|---|---|
|Initial external device query|Configured timeout1s; observed full call1.609547184s; no captured stdout/stderr|
|Exception|subprocess.TimeoutExpired, full traceback retained in parent.jsonl|
|GPU worker|Never spawned; no CUDA init/allocation/SDPA/FLA/JIT/gradient/timing calls|
|Cleanup external device query|Succeeded in0.162822932s|
|Cleanup external thermal query|Succeeded in0.345846569s|
|Whole campaign|**2.165812110s**, no watchdog signals|

The two successful observations are labelled `after_worker/*` by the cleanup
routine even though no worker was spawned. They are final observations, not a
second attempt to enter the operator pipeline. The initial timeout remains the
first failure; later success does not reverse it.

Actual final NVIDIA observations: GPU-462b4d1e-8acd-8721-7759-470ae5e4bc33,
NVIDIA GeForce RTX4050 Laptop GPU, driver591.62. Reported total6141MiB,
used0MiB, free5920MiB (NVIDIA integer-MiB resolution). Temperature51C,
SMclock1755MHz,memoryclock7000MHz, instantaneous power11.18W. No energy claim.
These external values **are not CUDA free/total or PyTorch allocator counters**.
No substitution of old Diagnostic002 measurements or these external values for
missing CUDA intake. CUDA free/total, allocated/reserved/peaks, kernel/compiler
latency and numerical/gradient errors are unavailable, not zero.

## Independent outcome

| Status | Result |
|---|---|
|CUDA_EXECUTION|NOT_TESTED|
|FLA_IMPORT|NOT_TESTED|
|RECURRENT_KERNEL|NOT_TESTED|
|CHUNK_KERNEL|NOT_TESTED|
|GRADIENTS|NOT_TESTED|
|BF16|NOT_TESTED|
|MEMORY_BUDGET|NOT_TESTED at runtime; analytical design passed|
|OVERALL_KERNEL_GATE|**PARTIAL**|

Read-only audit verifies49 frozen-source hashes against current files and source
commit,10 independent pre-run-review hashes,524 historical protected files and
all4 parent events. CPU/stdlib auditor and2 tamper/regression tests PASS; no GPU
rerun. Audit PASS means retained data/chronology agree, not optimized kernel PASS.

Observed failure: the mandatory external observation exceeded a deadline chosen
by us. Underlying cold-start/WSL/driver/scheduling cause is unknown. Later short
successful queries show external observations could complete at the end; they do
not prove a3s initial query would succeed, nor establish CUDA readiness.

## GPT-6 handoff

A001 memory amendment512MiB/1GiBfree/300s froze atd0fabef after44CPUtests and
independentPASS_PRE_RUN. Singlecampaign stopped before worker on first mandatory
SMItimeout1s (observed1.609547s), parent2.165812s. CleanupGPUexternalfree5920MiB,
driver591.62,temperature51C. No CUDA/FLA/JIT/kernel or optimizer execution; all
kernel/runtime-memory qualificationsNOT_TESTED,overallPARTIAL.524oldhashes intact.
Next only with a new explicit campaign authorization: separately freeze A002
observation deadline proposal (e.g.3s bounded by remaining300s), review parent
pre-worker failure/success paths, then one attempt. No cap increase, reset of
A001claim, modelGate004, fallback architecture or automatic retry.
