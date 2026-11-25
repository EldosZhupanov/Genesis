# FOUNDATION-BF16-001 — CPU-only preparation, 2026-11-25

**PASS_PRE_RUN**, independently source-bound. **GPU execution NOT AUTHORIZED;
all actual BF16 GPU stages NOT_TESTED.** Accepted FP32005/run001 was not replayed.
This is readiness for one separately authorized bounded attempt, not a forecast
of completing BF16 compilation within its budget or full-model qualification.

## Frozen handoff

- Branch `research/foundation-bf16-001-preparation`, base `afdbb7e`.
- Frozen source commit `2a752c85d1f5d8cad63616142eea80c3208bb7bd`.
- Source map343entries, SHA256
  `9c4a7dbe7e6cf044c9e34ddfb88bb63cd088b6d92144ef4247825fd4f0264e81`.
- Execution manifest SHA256
  **`b1957afb0536fc9857bc46b7bd3226f6a5bbf25011d0efcf9151aeb5fe7aa5e0`**.
- Independent reviewer `/root/bf16_pre_run_review`; exact source/config/protocol/
  cache/CPU-evidence bindings in
  [PRE_RUN_REVIEW.json](../experiments/FOUNDATION-BF16-001/PRE_RUN_REVIEW.json).
- [Prospective protocol](../experiments/FOUNDATION-BF16-001/PROTOCOL.md),
  [config](../experiments/FOUNDATION-BF16-001/CONFIG.json),
  [execution manifest](../experiments/FOUNDATION-BF16-001/EXECUTION_MANIFEST.json).

No canonical BF16 claim/run001 or real owner-approval record created. Preparation
config stays authorization=false. The future external record must bind the exact
manifest hash, original subsequent owner instruction and all proposed limits.

## What is implemented

Minimal official FLA0.6.0 generic Triton primitive harness, no new architecture:
B1/T64/H2/K=V32/chunk64, nonzero h0, two original beta regimes, two repeats.
Future stages: recurrent forward,32+32state continuation, chunk forward/state,
chunk backward and all six gradients, memory, then6timingcells with2warmup/5samples.
q/k/v and their gradients/output BF16; logalpha/beta/h0/state and their gradients
FP32. No blanket autocast or gate quantization. State orientation key-by-value.
Original update equation/loss/beta values retained. Recurrent is inference only;
chunk supplies backward. Official source, dependencies and kernels not changed.

The new runtime reuses005Supervisor/owned cleanup/emergency recorder,003journal/
witness checks and fsynced snapshot, original sample_memory/compare and two local
mathematical oracles. New finalizer/reconciliation/authorization are BF16-specific.
[Dependency map](../experiments/FOUNDATION-BF16-001/DEPENDENCY_MAP.md) and
[official dtype review](../experiments/FOUNDATION-BF16-001/DTYPE_REVIEW.md) document
boundaries. Source inspected from the SHA-verified official wheel; attempted
browser retrieval was unavailable, so no new remote-code import/download occurred.

## Mathematical checks and precision separation

Original FP32 fixtures preserved. New fixtures contain actual mixed BF16/FP32 inputs,
original inputs and independently computed FP64 scan/triangular references for both.
Independent reviewer recomputed64reference output/state/gradient checks. CPU-only
quantization diagnostics separate original-input changes from interface rounding;
future GPU comparisons use the exact quantized inputs. Output/gradient residual to
a rounded reference is an algebraic residual, not a separately identified internal
arithmetic error. Output rounding also changes backward loss cotangents; the
original loss and acceptance reference are never silently replaced to compensate.

Pre-existing BF16 tolerance budgets frozen BEFORE any GPU results:

| Comparison | atol | rtol | Additional relative L2 |
|---|---:|---:|---:|
| Recurrent output/continuation | .004 | .03 | none |
| Chunk output | .015 | .05 | none |
| FP32 states from BF16 operators | .015 | .05 | none |
| Six gradients/both references/repeats | .00002 | .08 | ≤.08 |

Every element must satisfy atol+rtol×abs(reference); finite/nonzero/dtype/shape
checks separate. Rationale in protocol uses BF16 unit roundoff2^-8, multiple
mixed-precision stages and near-zero gradients. These are engineering acceptance
budgets, not a guaranteed forward/backward error theorem or fitted GPU thresholds.
CPU input-quantization relative-L2: output .002879/.003519, h0gradient .002949/
.004527 (unit/negative); BF16 output interface rounding .001658/.001668. FP32 gate/
state interface rounding roughly2.5e-8. These are CPU representational diagnostics,
not GPU measurements. Full per-tensor data in
[CPU_REFERENCES.json](../results/foundation_bf16_001/preparation/CPU_REFERENCES.json).

## Cache audit and JIT uncertainty

Read-only FP32005 cache596files/73completegroups/11autotunes verified. New private
seed595files excludes the helperSO.73group-index files relocate511absolute child
paths; specialization hashes, CUBINs and11autotune records preserved. All596original
files unchanged. Eight FP32 cumsum groups are potential shared-gate candidates;
65other FP32 groups are NOT automatically BF16-compatible. Exact runtime compiler
specialization hash AND CUBIN must match before a cache hit is credited.
Autotune keys include dtype; FP32 JSON presence does not guarantee BF16 hit.
[73-row matrix](../results/foundation_bf16_001/preparation/CACHE_BF16_MATRIX.csv)
and [seed manifest](../experiments/FOUNDATION-BF16-001/CACHE_SEED.json) preserve
identities;73 is not an upper bound or prediction of required BF16 specializations.

Historical compile-call observations: A002243.619s;003254.940s;00550.080s with
13hits+6cold. WY examples20.858–64.449s; other cold examples2.853–15.450s.
No BF16 compilation measured. Conditional formula:
`6*cWY + nOther*cOther + autotuning + correctness/memory/timing + supervisor + unknown`.

| Planning scenario | Conditional seconds | Within proposed1170s work? |
|---|---:|---|
| Optimistic |407.303|yes|
| Evidence-based assumptions |975.054|yes|
| Conservative, not an upper bound |1931.390|no|

Counts/proxies/allowances are explicit assumptions, not confidence bounds.
Compiler-call wall includes handling; separate tuning allowance may conservatively
double-count some work. Unvisited BF16 configs, T32continuation and autotune tails
remain unknown. See
[resource estimate](../results/foundation_bf16_001/preparation/RESOURCE_ESTIMATE.json).

## Proposed new resource contract — requires owner approval

- Whole≤1200s; work cutoff1170s; owned cleanup1190s; cooperative worker1160s.
- Additional PyTorch allocated≤536870912B (512MiB).
- Native CUDAfree≥1073741824B (1024MiB), exact bytes logged BEFORE assertions.
- Static allocated estimate410027008B (~391.03MiB):24576Bqkv+9216Bgates/state+
  2097152Blive/adjoint allowance+5242880Bworkspace+268435456BL2flush+
  134217728Ballocator/reserve. It is not a measured BF16 peak or device-wide bound.
- Allocated, reserved and nativefree distinct; allocator lifetime peak plus sampled
  Driver/Runtime nativefree at intake/final, intermediate mem_get_info. No claim
  of continuous native monitoring. Intake must leave cap+128MiB headroom above
  the1024MiB minimum; unexpected OOM remains a saved failure.
- One attempt, no retry/resume/extensions.1200s is a proposed ceiling, not inherited
  FP32 permission and not a completion guarantee. Timeout→PARTIAL with owned cleanup.

Current GPU/temperature/free memory were not queried; only inherited RTX4050SM89
identity is known from accepted005. Future authorized CUDA-first worker must verify
actual UUID/device/versions/free bytes before any FLA import/kernel. Optional
NVIDIA telemetry runs post-worker only and is never a blocking prerequisite.

## CPU tests and independent review

| Evidence | Result |
|---|---|
| Final new supervisor suite003 |19PASS,6.30s|
| Final new worker suite003 |10PASS,32.50s|
| Persisted actual-entrypoint owned CPU integration003 |17witnesses,104comparisons,24norms,4gradient_pass,2repeatability,6timingcells; owned[]/errors[]|
| CPU reference recomputation |64checksPASS; direct and module CLI supported|
| Phase-scoped broader regression |235PASS,5SKIP,7DESELECT,40historical warnings,80.47s|
| Fresh legacy supervisor selection |29PASS,7DESELECT,2.75s|
| Fresh legacy import check |1PASS,.03s|
| Independent source-bound review |PASS_PRE_RUN, no blocking findings|

New negative tests cover dtype/shape/NaN/Inf, missing gradient, numerical mismatch,
save/journal errors, final snapshot failures, source/approval mismatch, consumed
claim, timeout, foreign processes and incomplete summary. Invalid output tensors
are hash-saved before raising. Every CPU mock event/summary explicitly marked
CPU_MOCK_NOT_GPU/GPU_BF16NOT_TESTED. Future post-run auditor supports saved numeric
checks without any GPU replay and does not claim full gate classification alone.

The broader selection excludes optimizer fitting, pre-execution claim/cache
assumptions and two stdlib import tests; the frozen old tests are unchanged.
Seven legacy supervisor cases that assert no canonical005claim are explicitly
excluded, not relabelled PASS. Eight old phase-invalid checks and one old combined
import FAIL remain retained in005. The fresh import passing does not erase old
failure. Forty historical fork warnings remain; old supervisors are not newly
certified by them. New supervisor tests run separately from Torch tests and require
one native parent thread. Logs are individually retained, not pooled as independent
scientific replication or an unqualified default-suite PASS.

Pre-freeze corrections discovered and preserved: ambiguous001CPU summary corrected
in002/003; final snapshot failure could leave overallGO, fixed/fault-tested; direct
CPU auditor script initially failed ModuleNotFoundError, raw stderr retained, fixed
before freeze and independently verified. Tolerances/formula/dependencies unchanged.
Initial attempts by a separate read-only reviewer encountered model-capacity
errors; the final independent reviewer completed the actual source-bound review.

## Preservation and next decision

343source/1552historical/97CPU-evidence hashes verified independently; old325source
closure and all old claims/checkpoints/raw bytes intact. Historical e7ec2af,
be76c58,afdbb7e remain ancestors. OriginalA002462/private001456/private002457/
original003549cache files and saved rawA002482/raw00319 rechecked by exact historical
004audit equality. FP32 results accepted as measured, never re-executed.

Next action is **separate explicit authorization** of one campaign bound to the
manifest SHA above and the1200/1170/1190/512MiB/1024MiB contract. Until then all
BF16 GPU stages remain NOT_TESTED; primitive gate remainsPARTIAL. No BF16 kernel,
JIT, training, optimizer, A/B models, Gate004, extra seeds, cloud job or push ran.

## Technical summary for GPT-6

CPU-only BF16001 PASS_PRE_RUN, source2a752c8/map343, manifestb1957afb0536fc9857bc46b7bd3226f6a5bbf25011d0efcf9151aeb5fe7aa5e0.
Official mixed dtype contract preserved, two FP64 references and three precision
error components predeclared;29new CPU testsPASS, owned full-entrypoint mockPASS.
Original73groups/11autotunes/596files unchanged; private595files/511relocatedrefs.
New1200s proposal conditional (975scentral/1931sconservative),512MiBallocated/
1024MiBfree; no completion promise. Independent read-only review bound to exact
source/config/cache hashes. BF16GPU NOT_TESTED, authorization REQUIRED; no full
model readiness or architecture-performance claim.
