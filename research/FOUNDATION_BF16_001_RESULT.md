# FOUNDATION-BF16-001/run001 — measured result, 2026-11-26

**BF16 primitive PASS, independent read-only audit PASS. OVERALL_PRIMITIVE_GATE GO
only for the frozen small primitive configuration, combining accepted FP32005 and
this BF16 evidence. Full models A/B, Gate004 and language training are unqualified.**
One explicitly authorized campaign completed; first blocking failure: **none**.
No retries, resume, extra GPU experiments, FP32 replay, optimizer or training.

## Execution and immutable provenance

Manifest `b1957afb0536fc9857bc46b7bd3226f6a5bbf25011d0efcf9151aeb5fe7aa5e0`;
frozen source2a752c85d1f5d8cad63616142eea80c3208bb7bd;
launchHEAD0a178d9b66eb408d74bf785b6a2464699e18afe4, ancestry independently checked.
Branch research/foundation-bf16-001-preparation. Clean Git before launch.
Independent exact PASS_PRE_RUN retained;343source/1552history/97CPUevidence and
595private seed/596original FP32 cache files verified before and after execution.

Actual owner approval stored outside Git/private cache:
`/home/eldos/.cache/genesis/authorizations/foundation-bf16-001-run001.json`,
SHA256 `368ace72c62044f574c643c4044032f43fa388e57787b283813d95f721910705`.
Frozen manifest/config remain authorization=false; the subsequently supplied
external record authorizes the exact command and unchanged contract. This records
an owner instruction, not a cryptographic identity proof.

Raw result freeze commit **73c64024be4d36aae0fa57d217b22f9276e372a7**, before CPU
audit; [raw manifest](../results/foundation_bf16_001/run001/RAW_SHA256.json) SHA256
`e3cabb8462886723f324ecf484f1536f59575679a1d2d799353d124521d954f7` covers39files.
All17numerical witnesses match logged hashes. No historical claim/checkpoint/report
or kernel/dependency modified. OriginalA002462/private001456/private002457/003549
cache preservation independently rechecked by exact historical004audit equality.
Private BF16 cache alone gained authorized JIT artifacts; all595seed bytes unchanged.

Historical command — **already consumed, DO NOT REPLAY**:

```bash
bash experiments/FOUNDATION-BF16-001/EXECUTE_AFTER_APPROVAL.sh /home/eldos/.cache/genesis/authorizations/foundation-bf16-001-run001.json
```

## Hardware, backend and frozen scope

Real NVIDIA GeForce RTX4050Laptop GPU, SM89, UUID462b4d1e-8acd-8721-7759-470ae5e4bc33.
Torch2.13.0+cu130, Triton3.7.1, official FLA0.6.0 generic Triton,
revision413ad2c655ece57b94bc9ddc51fdbd43cf09d984. FLA/einops wheel/RECORD and Triton
static source/dependency checks pass. CUDA driver API13010/runtime13000; NVIDIA
post-worker driver591.62. Exact paths/options in metadata/events. No backend substitution.

B1/T64/H2/K=V32/chunk64, nonzero h0, original beta ranges(0.1,.9)/(0.1,1.9), two
repeats. q/k/v and output/three corresponding gradients BF16; logalpha,beta,h0,
state and their gradients FP32. No blanket autocast, renormalization or beta remapping.
Canonical key-by-value recurrence and original loss unchanged:
`D=exp(log_alpha)*Mprev; M=D+beta*k*(v-k^T D)^T; o=q^T M`;
`loss=mean(output.float()**2)+mean(final_state**2)`.
Recurrent is inference-only; chunk provides all six gradients.

## Independent result statuses

| Requested status | Result and scope |
|---|---|
| CUDA_INTAKE | PASS, actual native device/version/memory checks |
| BF16_RECURRENT_FORWARD | PASS, both regimes/repeats and both FP64 oracles |
| BF16_CHUNK_FORWARD | PASS, both regimes/repeats and both FP64 oracles |
| STATE_CONTINUATION | PASS,32+32 outputs/states match full recurrent exactly |
| BF16_BACKWARD | PASS, four actual chunk backward executions |
| GRADIENTS | PASS,48six-gradient/oracle comparisons |
| REPEATABILITY | PASS, both regimes' gradient repeats bitwise identical |
| MEMORY | PASS within lifetime-allocator and sampled-native method |
| CACHE_REUSE | PASS for2exact inherited compiler keys/CUBINs;63cold specializations |
| STEADY_TIMING | PASS for6warm operator-region measurement cells |
| TELEMETRY_COMPLETENESS | PARTIAL, post-worker snapshots only |
| LOGGER_INTEGRATION / SUPERVISOR | PASS, witness integrity/owned settlement |
| OVERALL_PRIMITIVE_GATE | GO within this small FP32/BF16 qualification scope |

The frozen runtime names RECURRENT_FORWARD/CHUNK_FORWARD/CHUNK_BACKWARD map to the
BF16-named report fields above. No CPU mocks are counted as GPU evidence.

## Numerical accuracy and precision components

Independent auditor recomputed64FP64 reference records on original and actual
quantized inputs using sequential scan AND independent triangular solver. All
104GPU comparisons and104rounding decompositions reproduce from saved tensors:
32operator-output/state-oracle comparisons,48gradient-oracle,8continuation,
4chunk-v-recurrent-state and12gradient-repeat checks. Six gradients finite/nonzero,
correct dtype/shape.24norm events,4gradient_pass and2bitwise-repeat events reconcile.

Original elementwise criteria: recurrent atol.004/rtol.03; chunk/state .015/.05;
gradients .00002/.08 AND relativeL2≤.08. These were frozen before any GPU result.
Maxima below are across both regimes/repeats/oracles; column maxima may arise at
different elements. An absolute error above atol alone does not imply failure.

| Gradient | Max absolute error | Max relative L2 | Max error/elementwise allowance | Status |
|---|---:|---:|---:|---|
| q | 5.09813172196e-06 | 0.00521359593132 | 0.160081199496 | PASS |
| k | 1.71387801643e-05 | 0.00611046585554 | 0.552995520889 | PASS |
| v | 1.326846708e-05 | 0.00509038643952 | 0.194664163947 | PASS |
| log_alpha | 3.15415905608e-05 | 0.000618142297645 | 0.0233438642216 | PASS |
| beta | 7.15433528306e-06 | 0.00172134590046 | 0.0778696847991 | PASS |
| initial_state | 1.60265271107e-06 | 0.0078577446337 | 0.066318281075 | PASS |

Worst recurrent output/state maxabs .0019306810146758613/2.8327373302605707e-7;
chunk output/state .005755231439699589/.0044228219108463085. All pass their original
limits. FP32 state dtype does not imply FP32-level accuracy after mixed BF16
operators; these observed chunk-state errors must inform future model tolerances.
No threshold was relaxed and no value clipped/repaired.

Precision accounting remains separated:

1. Input quantization: two FP64 references on BF16-quantized q/k/v minus their
   original-FP32-input references. CPU diagnostics remain unchanged; e.g. output
   relativeL2 .002879/.003519 and h0gradient .002949/.004527 (unit/negative).
2. Actual GPU deviation is measured against the EXACT quantized-input FP64 result,
   not against original unquantized inputs or a same-dtype convenience baseline.
3. Interface rounding is cast(exact quantized-input reference) minus that reference.
   Actual-minus-rounded-reference is also retained. These are algebraic components,
   not a causal isolation of internal arithmetic or of loss-cotangent rounding.
   Max norms need not add. Original loss and acceptance reference are unchanged.

[Full104-row numerical/precision ledger](../results/foundation_bf16_001/post_run_audit/NUMERICAL_AND_PRECISION_LEDGER.csv),
[gradient norms](../results/foundation_bf16_001/post_run_audit/GRADIENT_NORMS.csv) and
[recomputation JSON](../results/foundation_bf16_001/post_run_audit/CPU_RECOMPUTATION_004.json)
retain per-regime/repeat/reference errors and decomposition data. The independent
read-only reviewer repeated this computation without importing FLA/Triton/CUDA.

## Measured time, cache and JIT costs

SUMMARY whole118.133540473s, WATCHDOG118.135948631s, external launcher118.276138542s.
Last worker event114.627789027s, owned cleanup done118.108566158s; all within
cooperative1160/work1170/cleanup1190/whole1200 deadlines. One worker+two optional
telemetry children, each exited/settled; owned_remaining=[], cleanup_errors=[],
first_error=null and empty hard-deadline journal. No extra use of remaining budget.

65compiler_begin/65compiler_return:2exact inherited hits .010839568s +63cold misses
83.882880904s =83.893720472s total compiler-call wall; longest6.679160986s. The two
hits are FP32 gate-cumsum specializations, not FP32 substitutes for BF16 qkv kernels.
Six BF16 WY candidates total18.135189911s. Actual whole campaign118.134s was
shorter than the conditional975s central total-campaign scenario; measured
compiler-call wall83.894s. That estimate was not a measurement or guarantee and
is retained unchanged. Do not infer future full-model JIT time.

Compiler-call wall includes loading/compilation handling, not pure compilation or
all autotuning/import/synchronization time. Remaining campaign wall is not assigned
to a single cause. No compiler calls during saved steady samples. Candidate binary
existence is distinct from completed autotuning and from selected runtime launch.

Post-cache136complete groups/20autotunes/1109files;63new complete groups, old73
retained. Every returned hash maps to completeSM89/Triton3.7.1metadata and recorded
CUBIN SHA. This is provenance verification, not individual numerical qualification
of every unselected autotune candidate or automatic future reuse approval.
[Compiler call ledger](../results/foundation_bf16_001/post_run_audit/COMPILER_CALLS.csv)
and [post-cache inventory](../results/foundation_bf16_001/post_run_audit/POST_CACHE_SHA256.json)
are retained; original/private seed bytes never normalized or deduplicated.

## Actual memory and warm timing

Native intakefree5318377472B (5072MiB), total6438780928B, allocated/reserved0/0.
Lifetime peak additionalallocated268652544B (256.20703125MiB), peakreserved270532608B
(258MiB). Autotuner256MiB L2 flush buffer is included. Cap536870912B not extended.
18memory snapshots; minimum observed and final nativefree5020581888B (4788MiB),
above1073741824B; Driver/Runtime final values agree. This is sampled free memory,
not continuous proof of device-wide free at every instant.

Final observation allocated**124928B**, reserved270532608B. Do not claim zero or
that all tensor references were freed before this snapshot. The frozen runtime
comment about references leaving the frame is inaccurate; remaining locals retain
live tensors. Preserve source unchanged; the actual lifetime peak/nativefree checks
remain valid. Post-worker NVIDIA observation is a different process/time scope.

Two warmup +five measured repetitions per cell, synchronized CUDA events and wall.
Backward excludes its graph-building forward. All actual samples retained:

| Regime | Operator | Median CUDA-event ms | Min–max ms | Median wall ms |
|---|---|---:|---:|---:|
| unit | recurrent_forward | 1.899392 | 1.318816–2.178688 | 1.997541 |
| unit | chunk_forward | 2.964576 | 2.772384–3.415840 | 3.052058 |
| unit | chunk_backward | 4.616192 | 3.799936–6.455296 | 4.782651 |
| negative | recurrent_forward | 1.818912 | 1.299616–2.256576 | 1.947826 |
| negative | chunk_forward | 2.889280 | 2.308096–4.532640 | 3.006512 |
| negative | chunk_backward | 5.082112 | 3.996672–7.083904 | 5.293499 |

These are Python-dispatched operator-region times, including launch/synchronization/
scheduling gaps, not pure individual-kernel latency. Five-sample variability is
substantial; no statistical stability, throughput advantage or energy efficiency
is established. Post-worker telemetry57C/SM210MHz/memory810MHz/power5.97W is not
concurrent timing metadata; completeness PARTIAL. No comparison to a full Transformer.

## Audit, tests and limitations

[Independent post-run review](../results/foundation_bf16_001/post_run_audit/INDEPENDENT_POST_RUN_REVIEW.md):
PASS bound to rawfreeze/source hashes. Frozen CPU numerical auditor also passes
144checks (64reference checks+80saved operator/gradient subset checks); full new
post-run analyzer recomputes all104primary comparisons/precision components,
repeatability, memory/deadlines/cache/bindings. CPU only; no GPU replay.
Eight new negative/positive validation tests PASS1.94s. New analyzer initially
emitted a requires_grad-to-scalar warning in CPU_RECOMPUTATION_001.stderr;
detach-only correction in this new analysis code, preserved first evidence,
002/003/004recomputations agree and are warning-free. Frozen GPU code untouched.

Phase-scoped CPU regression243PASS/5SKIP/7DESELECT/40historical warnings77.85s;
separate hermetic BF16 supervisor19PASS6.95s. Four optimizer-fitting cases and
phase-invalid cache/import checks explicitly excluded; old full-suite failures
and fork warnings remain under original records, not erased or relabelled PASS.
CPU unit regression uses tiny fixtures/meta parameter counts; fullscaleA/B execution
was not performed. No unqualified default-suite green claim.

Remaining limitations: tiny fixed inputs/two regimes, two repetitions not independent
model trials; no BF16 length sweep beyondT64andT32continuation, no padding/variable
length/document-reset/fullmodel/optimizer/language-quality qualification. No new
checkpoint, cloud job, model training, additional experimental seed or push.

## Technical handoff for GPT-6

FOUNDATION-BF16-001/run001 PASS/primitiveGO in frozen scope; independent auditPASS.
Actual official generic Triton on RTX4050SM89: recurrent+chunk+32/32state+4backward,
6grad×2oracles×2regimes×2repeats, alloriginaltolerances; repeatgradsbitwiseequal.
WorstgradientrelativeL2 .007857744633705, ratio.552995520888832. Peakallocated
268652544B/reserved270532608B/minnativefree5020581888B; finalallocated124928B.
Whole118.134s,65compilerreturns(63cold/2hits),83.894s compilerwall;6timingcells above.
Manifest/source/raw hashes retained; no first blocker. FullmodelA/B and Gate004
remain unqualified. Next proposal is CPU-only model GPU-gate design/integration
planning, not automatic execution or language training.
