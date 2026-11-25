# FOUNDATION-BF16-001 — prospective operator qualification

Preparation 2026-11-25. CPU-only; **NO GPU EXECUTION AUTHORIZED**.
User accepted FP32 BACKWARD005; never repeat that campaign or consume its claim.
This independent BF16 experiment tests correctness/compatibility, not architecture
quality, model training, novelty or superiority. All previous artifacts immutable.

## Question, inputs and mathematical contract

Can pinned official FLA0.6.0 generic Triton recurrent and chunk GDN implement
this small BF16/mixed-precision recurrence, state continuation and six gradients,
within predeclared numerical/memory/time limits on RTX4050 Laptop SM89?

B1,T64,H2,K=V32; chunk64; nonzero h0; the SAME two original FP32 fixtures,
with q/k/v explicitly converted ON CPU once to BF16. Gates log(alpha),beta and h0
remain FP32. No autocast, internal q/k normalization, beta sigmoid or changes to
beta ranges (0.1,.9)/(0.1,1.9). No extra random seeds; two repeats per regime.
Canonical key-by-value state [B,H,K,V], q/k/v [B,T,H,D], gates [B,T,H].
`D=exp(log_alpha)*Mprev; M=D+beta*k*(v-k^T D)^T; o=q^T M`, scale1.
Loss unchanged: `mean(output.float()**2)+mean(final_state**2)`.
Original FP32 arrays remain in the new CPU fixtures for precision diagnostics.
Exact file hashes are frozen by SOURCE_SHA256.json; no future tolerance fitting.

Official FLA chunk.py casts output to q dtype, gradients dq/dk/dv to their input
dtypes, dg/db to gate dtypes; h0/dh0 and final state use FP32. Recurrent allocates
output like v and final_state explicitly FP32. Hence q/k/v/output/dq/dk/dv BF16;
log_alpha/beta/h0/state/dg/db/dh0 FP32. Fused recurrent is inference-only, called
under no_grad; six-gradient qualification uses chunk only. No claim every lower
precision gate combination is unsupported: this is the chosen safe explicit contract.
Both beta regimes are supplied as raw FP32 values; allow_neg_eigval=False merely
disables the optional sigmoid mapping and does not prohibit external beta>1.
State_v_first=False; no variable-length/CP fields; chunk_size64 is supported.

## References and precision accounting

Two independent FP64 CPU implementations: sequential scan and triangular solver.
Both are recomputed on the ACTUAL mixed-dtype inputs promoted exactly to FP64.
No rounding is applied to keys after conversion and no renormalization changes
inputs. Compare GPU to both references, not just a same-dtype implementation.

For each output/state/gradient record separately:

1. Input quantization effect: exact FP64 reference(actual BF16-quantized inputs)
   minus exact FP64 reference(original FP32 inputs).
2. Total GPU deviation at the quantized input: actual GPU result minus that exact
   FP64 quantized-input reference. This is the primary correctness comparison.
3. Interface rounding: cast(exact quantized-input reference to actual output or
   gradient dtype) minus exact reference. Also record actual minus rounded exact
   reference. These two terms algebraically sum to item2; the latter residual is
   NOT a separately identified internal-arithmetic error and is not additive in
   max norms. Rounding of the output also perturbs loss cotangents in backward;
   that contribution is included in total gradient deviation, not isolated as a
   new loss or silently subtracted from the acceptance criterion.

CPU_REFERENCES.json contains pre-GPU input/rounding diagnostics. They are not
measurements of GPU numerical accuracy. No BF16 GPU output has been inspected.

## Prospective numerical limits

The earlier Gate003 BF16 limits are retained as engineering acceptance budgets:

|Comparison|atol|rtol|relative-L2 additional|
|---|---:|---:|---:|
|Recurrent output / recurrent continuation output|.004|.03|none|
|Chunk output|.015|.05|none|
|FP32 state against FP64, continuation, chunk-v-recurrent|.015|.05|none|
|All six gradients, both FP64 oracles, repeats|.00002|.08|≤.08|

Every element must satisfy `abs(actual-reference) <= atol+rtol*abs(reference)`;
finite/shape/dtype checks independently mandatory. Six gradients must be present,
finite and nonzero. Both repeats pass both references and each other; bitwise
identity is recorded, not assumed. No clipping, output repair or tolerance change.

Rationale: BF16 unit roundoff 2^-8≈.00390625, vs FP32 2^-24. q/k/v quantization,
BF16 intermediate matrices and BF16 gradient writes coexist with FP32 accumulation
and state. T64 contains multiple updates and near-zero reference components, so
FP32 limits would conflate interface rounding with operator errors. Tolerances
are pre-existing independent engineering budgets (roughly8–20 unit-roundoff
relative units plus absolute near-zero floors), not a theorem guaranteeing
backward stability. Even FP32 state depends on BF16 intermediates, so a tight
FP32 state tolerance is not justified. The extra .08 gradient relative-L2 limit
rejects distributed errors hidden by absolute floors. The CPU-only quantization
and rounding diagnostics substantiate representational scales without fitting to
future GPU results. A failure remains a failure and requires a new protocol.

## Future ordered campaign and recorded evidence

CUDA-first native Driver/Runtime intake verifies UUID462b4d1e-8acd-8721-7759-470ae5e4bc33,
RTX4050/SM89 and exact free/total/status before any assertions. Log allocator
allocated/reserved/lifetime peaks separately. No mandatory pre-worker NVIDIA query.

For each regime and each of two repeats: recurrent forward; recurrent continuation
32+32 with unchanged gates and FP32 state; chunk64 forward; both-reference output/
state and cross-state comparisons; chunk backward; all six gradients against both
FP64 references; finite/nonzero checks; repeat comparison. Save/hash each numerical
witness immediately. First blocker stops, with original traceback/error witness.
17witness files when complete:16correctness files+timings;104comparisons,
24gradient norms,4gradient_pass,2repeatability and6timing events.

Only after all correctness stages PASS:2warmup+5samples for recurrent forward,
chunk forward and chunk backward in both regimes (6cells). CUDA synchronization
and events/wall times; backward graph construction excluded from backward timer.
Any compiler call during saved steady samples invalidates that timing cell.
Separate compiler cache load/JIT/autotune from warm execution; no microkernel or
full-model claim from these Python-dispatched operator-region times.

## Pinned dependencies, private cache and provenance

Same reviewed FLA0.6.0 revision413ad2c655ece57b94bc9ddc51fdbd43cf09d984,
Torch2.13.0+cu130, Triton3.7.1, NumPy2.5.4, einops0.8.2. WheelSHA/RECORD and
Triton static-source/RECORD audits inherited and repeated. No third-party GPU
package imports during preparation, no installs/upgrades/kernel modifications.
Environment matches005 (generic Triton, no dispatch/TMA/TileLang/Gluon/fast ops,
TRITON_F32_DEFAULT=ieee, FLA_CACHE_MODE=disabled).

FP32 source cache73complete groups/11autotunes/596files rehashed read-only.
Private BF16 seed595files:73complete8-file groups+11autotunes, exclude cuda_utils.so.
Only group-index child paths rewritten in new copy; original cache unchanged.
Keep specialization hashes and autotune keys; no deduplication by CUBIN content.
Most FP32 operators require new BF16 pointer specializations. FP32 gate cumsum may
be shared only if exact specialization hash/CUBIN matches. Never execute a known
FP32 binary in place of a BF16 specialization, and never count mere CUBIN existence
as numerical PASS. Old autotune records are retained under their original keys;
BF16 dtype keys may miss. Partial/new helper files are not pre-approved for reuse.

## Proposed resource contract, NOT owner authorization

Whole≤1200s, work1170s, cleanup1190s, cooperative check1160s. This is a NEW
proposal derived from historical compiler costs, not inheritance of the consumed
FP32600s permission. Resource estimates document optimistic/evidence-based/
conservative scenarios and unvisited-specialization uncertainty. Completion is
not guaranteed; uncertainty is handled by safe stop/PARTIAL, never retry/extensions.

Additional PyTorch allocated≤536870912B, native CUDAfree≥1073741824B. Static
estimate410027008B includes BF16 payload, FP32 state/adjoints, generous workspace,
256MiB autotuner L2 flush,128MiB allocator/reserve. Reserved/device-wide memory
are separate from allocated. Per-process cap and exact sample-before-assert guards.
Native intake/final Driver/Runtime snapshots and intermediate mem_get_info;
allocator lifetime peak, not continuous device-wide nativefree monitoring.

Reuse005single-native-thread supervisor, absolute-deadline ownership/cleanup,
emergency fd, journal/witness hash validation and fsynced snapshots. New finalizer
must demote BF16/overall GO on any save/journal/finalization failure, preserve first
error, never restore alarms while owned processes remain. Entry time includes
preflight/commands;250ms startup reserve retained, not a hard-real-time OS guarantee.
Optional post-worker NVIDIA telemetry timeout3s, within the same deadline; failures
reduce metadata completeness and do not override an earlier scientific error.

## Authorization and phase-aware validation

No preparation creates actual authorization, canonical claim or run001. Future
external owner record binds exact EXECUTION_MANIFEST SHA256 and all proposed
limits, max_campaigns1, actual subsequent owner instruction. It must be outside
repo/private cache. Exact source-bound PASS_PRE_RUN is necessary but not permission.
Clean frozen Git/ancestry and input/dependency/cache verification precede worker.
Only the supervisor's two newly-created startup logs may be untracked at intake.
No repeat/resume or old claim reuse; no BF16 execution under current task.

CPU full actual worker entrypoint uses explicit backend mocks, every event/summary
marked CPU_MOCK_NOT_GPU/GPU_BF16 NOT_TESTED; no FLA/Triton import or real CUDA API.
Positive and negative dtype/shape/NaN/Inf/missing-gradient/numerical/save/journal
checks; actual owned child/full finalizer, no-retry/timeout/foreign process checks.
Torch CPU and fork/supervisor tests run in fresh separate processes. Phase-aware
cache checks allow new post-run files while preserving every seed hash; preparation
requires exact membership. Test outputs/claims use hermetic temp directories.
Nine historical005post-run FAILs and all prior warnings remain unmodified.

Decision: PASS_PRE_RUN only with exact independent source-bound review; otherwise
GO_DESIGN_ONLY or NO-GO_DESIGN. All GPU statuses remain NOT_TESTED, inheritedFP32PASS.
Even future BF16GO qualifies this small primitive only, not full A/B/Gate004.
No optimizer/training/models/extra seeds/cloud/push. Separate explicit owner approval
is mandatory before one future bounded GPU campaign.
