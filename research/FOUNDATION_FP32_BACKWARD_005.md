# FOUNDATION FP32 BACKWARD005 — executed result, 2026-11-24

**FP32 qualification PASS; OVERALL_PRIMITIVE_GATE PARTIAL; BF16 NOT_TESTED.**
The one explicitly authorized run001 completed without a blocking failure.
This qualifies the original small FP32 chunk GDN primitive and its gradients on
RTX4050 Laptop SM89. It does not qualify BF16, full models A/B, language training,
architectural quality, or energy efficiency. No further GPU execution occurred.

## Authorization, source and preserved evidence

- Manifest SHA256: `1d86253a336d2230ce85f94b1335100ea85a512c1e80ec5c878335d31c209320`.
- Reviewed sourcefreeze: `5b86069aa427e2465a1e6bfd326e39cef43d8c6e`;
  launchHEAD: `32c84aceb2f8082694681141ea56608309d94870`, verified ancestry.
- Branch: `research/foundation-fp32-backward-005-preparation`, clean before launch.
- Immutable raw result commit: `e7ec2af`. Raw manifest SHA256:
  `55bb7f721cedc4698c6472791d9266dc6461733b6c33df4602cf0d84fb178598`.
- Real owner approval recorded outside Git and private cache:
  `/home/eldos/.cache/genesis/authorizations/foundation-fp32-backward-005-run001.json`;
  SHA256 `8a4e698949a6961a5bd197194f63258b460a87a463c708864647b6050fa0dd7a`.
  The frozen manifest/config retain their prospective authorization=false fields;
  actual subsequent approval is bound by the external record and campaign claim.
- Before launch: manifest,325source,1356history,115CPU evidence,545private seed
  files verified; canonical claim/run001 absent. Native driver-only preflight
  enumerated GPU without allocating model tensors or executing an operator.
- After execution: the same inputs and all549original003cache files unchanged.
  Historical A002/001/002/003 claims, raw evidence, checkpoints and dependencies
  preserved. All36raw files and9numerical witness files hash-verified.

Official FLA0.6.0 generic Triton `chunk_gated_delta_rule`, revision
`413ad2c655ece57b94bc9ddc51fdbd43cf09d984`; no kernel modifications/fallback.
Torch2.13.0+cu130, Triton3.7.1, NumPy2.5.4; dependency RECORD/wheel bindings saved.
GPU UUID `462b4d1e-8acd-8721-7759-470ae5e4bc33`, SM89. Native CUDA driver API13010
(13.1), runtime13000(13.0); post-worker NVIDIA driver version591.62.
Exact environment and kernel path are in raw metadata/events.

## Frozen scope and result statuses

B1/T64/H2/K=V32, chunk64, nonzero initial state, FP32 only. Beta fixtures in
(0.1,0.9) and (0.1,1.9), externally supplied without sigmoid; two repeats each.
No full forward sweep repeated. State is key-by-value [B,H,K,V].

`D=exp(log_alpha)*Mprev; M=D+beta*k*(v-k^T D)^T; o=q^T M`.
Loss: `mean(output**2)+mean(final_state**2)`, unchanged. Gradient checks include
q,k,v,log(alpha),beta,initial_state. The two mathematical references are FP64
sequential recurrence and FP64 independent triangular solve, not GPU speed baselines.

| Status | Result |
|---|---|
| CUDA_INTAKE | PASS |
| FP32_FORWARD | INHERITED_VALIDATED_A002; four current forward witnesses also PASS |
| LOGGER_INTEGRATION | PASS |
| SUPERVISOR | PASS for actual005 campaign |
| FP32_BACKWARD | PASS |
| GRADIENTS | PASS |
| MEMORY | PASS within frozen sampled-native/lifetime-allocator method |
| CACHE_REUSE | PASS for returned verified specializations |
| STEADY_TIMING | PASS, limited small-operator measurements |
| TELEMETRY_COMPLETENESS | PARTIAL |
| FP32_GATE | PASS (frozen runtime label GO) |
| BF16 | NOT_TESTED |
| OVERALL_PRIMITIVE_GATE | PARTIAL |

## Numerical evidence

Independent read-only reviewer recomputed both FP64 references from frozen inputs;
they exactly match saved CPU oracle tensors. All48gradient/oracle comparisons,
16output/state comparisons and12repeat-gradient comparisons pass. All six
gradients are finite/nonzero. Both repeats are bitwise equal for all six gradients.
9witnesses,76comparison events,48norm events (norms logged once per oracle),
4gradient_pass/4forward/4backward events reconcile.

Original gradient criterion: `abs(error) <= 2e-6 + .02*abs(reference)` AND
relative-L2≤.02. Thus maximum absolute error alone is not the acceptance criterion.
Original forward/state criterion: atol5e-4, rtol.003. No threshold changed.
Maxima below are over two regimes, two repeats and both independently recomputed
FP64 references; maxima in different columns need not come from the same element.

| Gradient | Max absolute error | Max relative L2 | Max error/elementwise allowance | Status |
|---|---:|---:|---:|---|
| q | 4.62226970766e-07 | 0.000409727655806 | 0.108562794892 | PASS |
| k | 1.95495016411e-06 | 0.000627419963467 | 0.31072288226 | PASS |
| v | 9.6451391955e-07 | 0.000657373345528 | 0.23247864383 | PASS |
| log_alpha | 6.71262416476e-06 | 0.000161861087638 | 0.0153378584356 | PASS |
| beta | 1.46138226249e-06 | 0.000319217306891 | 0.0880110694954 | PASS |
| initial_state | 2.17157890388e-07 | 0.000946674016006 | 0.077933029927 | PASS |

Worst forward/state maxabs `0.0004099004748981949`, ratio `.7749491826421324`.
[All per-regime/repeat/oracle checks](../results/foundation_fp32_backward_005/post_run_audit/NUMERICAL_CHECKS.csv)
and [CPU recomputation](../results/foundation_fp32_backward_005/post_run_audit/CPU_RECOMPUTATION_002.json)
retain full detail, gradient norms, oracle agreement and bitwise-repeat evidence.

## Time, compilation and cache

Whole campaign83.631014976s (frozen600s); external launcher83.853707509s.
Worker command75.566498472s; whole includes startup, telemetry, finalization and
owned cleanup. Work finished before570s, cleanup before590s. Exactly one worker,
no retries/resume, no deadline signal; owned_remaining=[] and cleanup_errors=[].
No primary error occurred. `_POSIX_C_SOURCE` compiler warning retained in stderr;
not a failed compiler return.

19compiler begins/19returns:13verified inherited disk hits (.190099688000373s),
6cold misses (49.89013298300051s), sum50.080232671000886s.
Two new WY backward variants20.857586055/28.563089709s; four reverse-cumsum variants
.108177100/.121696696/.112817668/.126765755s.
Compiler-call wall includes cache loading/compilation handling, not pure GPU
execution or all campaign overhead. No new compiler return in saved timing samples.
These counts are observed compiler entry calls, not a count of every kernel launch
or all in-memory JIT cache hits. Autotune candidates do not imply runtime selection.

Each returned specialization matches exact metadata hash, Triton3.7.1, SM89 and
CUBIN SHA. Read-only post-cache inventory:73complete groups,11autotune records,
596files. Seed545files unchanged;51added files. This inventory is not blanket
permission to reuse partial/helper files; any future copy requires group review.
[Compiler calls](../results/foundation_fp32_backward_005/post_run_audit/COMPILER_CALLS.csv)
retain specialization/CUBIN hashes and costs.

## Memory and timing

Intake nativefree5318377472B (5072MiB), device total6438780928B; allocated/reserved0/0.
Lifetime peak additionalallocated268750848B (256.30078125MiB), reserved270532608B
(258MiB). The256MiB autotuner L2 flush buffer is included in the allocator peak.
Frozen additionalallocated cap536870912B was respected without extension.
21saved memory snapshots; minimum observed CUDAfree4664066048B (4448MiB), above
1073741824B. Final allocated0/reserved270532608B; native driver/runtime both report
free4664066048B. Nativefree is sampled, not a continuous device-wide lower-bound
proof; reserved and non-PyTorch device allocations are distinct from allocated.

Two warmup and five measured repetitions per cell; synchronized CUDA events and
wall times. Backward timing excludes its graph-building forward. All raw samples
remain in timings.pt/events and the CPU audit JSON.

| Regime | Operator | Median CUDA-event ms | Min–max ms | Median wall ms |
|---|---|---:|---:|---:|
| beta (0.1,0.9) | chunk_forward | 1.484576 | 1.213536–2.942784 | 1.564344 |
| beta (0.1,0.9) | chunk_backward | 3.600384 | 2.816224–4.386816 | 3.737351 |
| beta (0.1,1.9) | chunk_forward | 2.353152 | 1.558528–2.845696 | 2.612436 |
| beta (0.1,1.9) | chunk_backward | 4.640064 | 4.214112–7.208736 | 4.793999 |

These measure the Python-dispatched operator region, including launch/synchronization
and scheduling gaps, not individual fused-kernel duration. Tiny shapes, five samples
and variability prevent scaling/full-model throughput claims. Thermal57C,SM210MHz,
memory6000MHz,power8.38W were observed only after worker exit, not during timings.
No energy efficiency or A-vs-B architecture advantage is established.

## Independent audit and CPU regression limitations

[Independent read-only review](../results/foundation_fp32_backward_005/post_run_audit/INDEPENDENT_REVIEW.md)
PASS, bound to raw/source hashes. Reviewer used CPU Torch only, CUDA uninitialized,
no FLA/Triton import, JIT, NVIDIA query, GPU replay or edits. A separate result
auditor with eight positive/negative controls passes (8PASS,2.28s).

Broad post-run CPU regression is **not wholly green**:

- Separate supervisor suite29PASS/7FAIL,2.76s. All seven frozen preparation tests
  assert canonical claim absence; run001 legitimately created that immutable claim.
  Six correctly reject invalid approval and then fail their absence postassertion;
  one fails its absence preassertion. Do not delete claim or rewrite frozen tests.
- Remaining suite236PASS/2FAIL/5SKIP/4optimizer tests DESELECTED,81.05s,40warnings.
  One strict pre-run cache-membership guard expects545files; successful JIT added51,
  while all545seed hashes remain unchanged. The other test asserts no Torch import
  in a combined Torch suite; fresh-process replay passes1/1 in.03s.
- Old fork-after-Torch warnings preserved; old supervisors are not thereby declared
  safe. Actual005 parent recorded one native thread before fork/timers and bounded
  owned cleanup; no process-lifecycle failure in this campaign.

The nine FAILs are test-phase/isolation limitations, not discarded evidence or GPU
numerical failures. No frozen source/tests were patched. The eight new auditor
controls reject NaN/Inf, wrong shape/dtype, tolerance and relative-L2 violations.
No optimizer tests or training were run. Logs retained under post_run_audit/.

## Replay and decision

CPU-only verification, safe to repeat:

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B tools/audit_foundation_fp32_backward005_result.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q tests/test_foundation_fp32_backward005_result_audit.py
```

Actual historical command, **already consumed; do not replay**:

```bash
bash experiments/FOUNDATION-FP32-BACKWARD-005/EXECUTE_AFTER_APPROVAL.sh /home/eldos/.cache/genesis/authorizations/foundation-fp32-backward-005-run001.json
```

No new kernel claim, further seed, BF16, Gate004, modelA/B execution, optimizer,
training, cloud or push is authorized by this result. Next justified action is
CPU-only preparation of a distinct BF16 qualification with prospective tolerances,
resource estimate, verified private cache and independent review; execution needs
separate explicit approval. Full model GPU qualification remains gated on BF16
and a separate model-level streaming/cache/correctness/performance protocol.

## Technical handoff for GPT-6

FP32-BACKWARD005/run001 PASS independently audited: two beta regimes×two repeats,
six gradients×twoFP64oracles,48gradient checks+16output/state+12repeat checks.
Worstgradient ratio.310722882259579, relativeL2.00094667401600557;
peakallocated268750848B/reserved270532608B/minnativefree4664066048B.
Whole83.631s; compiler19calls=13hits+6cold,50.080s. Four operator medians reported
above, not architecture comparisons. Source/manifest/rawfreeze hashes retained.
First blocker: none. General primitive PARTIAL because BF16 NOT_TESTED.
Nine preserved CPU regression failures require phase-aware future test isolation;
none justifies modifying historical records or repeating the consumed campaign.
