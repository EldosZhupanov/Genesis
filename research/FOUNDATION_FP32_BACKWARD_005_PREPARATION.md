# FOUNDATION FP32 BACKWARD005 — prospective preparation

Final handoff2026-11-24; source preparation2026-11-23.
**PASS_PRE_RUN, CPU preparation only. GPU execution awaits separate owner approval.**
No GPU campaign, CUDA initialization, NVIDIA query, actual FLA/Triton execution,
JIT compilation, optimizer, training, BF16, model gate, cloud job or push occurred
in005 preparation. CPU mocks must not be read as GPU numerical results.

## Frozen execution package

Branch `research/foundation-fp32-backward-005-preparation`, base
`cba69995476735b740f5d08b16ad4640fd5d34c2`.
Source freeze **`5b86069aa427e2465a1e6bfd326e39cef43d8c6e`**.

| Artifact | SHA256 |
|---|---|
|[Protocol](../experiments/FOUNDATION-FP32-BACKWARD-005/PROTOCOL.md)|b156f2fb6446e7a34016b01fac81ecadc8037e459a471a4ecda0a05cadfaf749|
|[Config](../experiments/FOUNDATION-FP32-BACKWARD-005/CONFIG.json)|de40841d51132b5c434895130c461a6579bc1aa6b5edf830bc9ad9699082116d|
|[325-entry source/data map](../experiments/FOUNDATION-FP32-BACKWARD-005/SOURCE_SHA256.json)|2b33169812653f4d939017724962265222a35d626337e872f1e9a6bce8182113|
|[Private-cache manifest](../experiments/FOUNDATION-FP32-BACKWARD-005/CACHE_SEED.json)|50fdb624832440fa0d0f3d5ec8f9d3319a9e69a864b840846c4f1b8a0abd0c0d|
|[Independent source-bound review](../experiments/FOUNDATION-FP32-BACKWARD-005/PRE_RUN_REVIEW.json)|f4508e01e48d49acc0a512653f46f64f12ac24c7caf046315999cd5f3f472077|
|[Execution manifest](../experiments/FOUNDATION-FP32-BACKWARD-005/EXECUTION_MANIFEST.json)|1d86253a336d2230ce85f94b1335100ea85a512c1e80ec5c878335d31c209320|

The source map binds original worker/math/logger/fixtures, new runtime/tests,
protocol/config/cache index and saved CPU evidence. Review/manifest are later
separate records to avoid recursive self-hashing. No frozen source was changed
after5b86069. Configuration execution_authorized remains false; approval is a
separate future external record bound to the exact execution-manifest SHA256.

## Resource and mathematical contract

| Limit | Prospective value |
|---|---:|
| Whole campaign |600s maximum|
| Work cutoff |570s|
| All owned-process cleanup |By590s|
| Cooperative worker check |560s|
| Additional PyTorch peak allocated |536870912B /512MiB|
| Remaining native CUDAfree |1073741824B /1024MiB minimum|
| Campaigns |One; no retry/resume/extension|

Keep original B1/T64/H2/K=V32/chunk64, nonzero h0, FP32 only; original beta
ranges(0.1,0.9)/(0.1,1.9), two repeats, six gradients q/k/v/log_alpha/beta/h0,
two independent FP64 CPU oracles. Same objective
mean(output.float()²)+mean(final_state²); output/state atol5e-4,rtol.003;
gradients atol2e-6,rtol.02 AND relative-L2<=.02. The fixed original fixtures and
CPU_ORACLES.pt hashes are frozen. No kernel/model/math/tolerance changes.

Official fla-core0.6.0 generic Triton, revision
413ad2c655ece57b94bc9ddc51fdbd43cf09d984; Torch2.13.0+cu130/Triton3.7.1;
exact FLA/einops wheel/RECORD byte checks repeated. Installed inspected Triton
sources/RECORD and historical004 provenance rechecked without a GPU import.
This does not newly establish the current GPU/driver or independently sign every
installed native-library byte. Future native intake must validate actual device.

Static memory403850240B includes the256MiB autotuner L2flush,128MiB reserve,
82944Bpayload and1114112Bmodelled workspace/adjoints;133020672Bmargin to cap.
Allocated/reserved/native CUDAfree remain separate observations. Native independent
Driver/Runtime checks occur at intake/final; intermediate memory snapshots use
torch.cuda.mem_get_info. No continuous native observation is claimed.

The00485.749/208.761/569.597s scenarios remain conditional planning estimates.
Neither600s completion nor backward memory peak is established by CPU tests.
Missing WY/reverse-cumsum specialization costs and later keys remain uncertain.

## Private cache and preservation

New private cache:
`/home/eldos/.cache/genesis/foundation_kernel_003_deps/triton_fp32_backward005_run001`.
Exactly **545files=67completegroups×8files+9autotuneJSONs**.
All specialization hashes, group identities and autotune directory keys remain.
Only67group-index JSONs rewrite469absolute child paths into the new copy.
The other478files, including all9autotune records, are byte-identical to003.
Exclude one helperSO and three incomplete WY IR files; no unsupported binary or
deduplication by CUBIN bytes. Autotune completion and runtime launch are not implied
by a complete CUBIN. Cache is seeded and verified, not executed or warmed on GPU.

1356 protected historical tracked files, original003549cache files and the older
preservation maps remain intact. Older A002/private001/private002462/456/457hashes
and old claims/raw/checkpoints covered by those maps are unchanged. Live handoffs
are only extended; previous text is retained verbatim.

## CPU checks actually completed

| Suite | Actual result |
|---|---|
|[Final003+005 supervisor tests](../results/foundation_fp32_backward_005/preparation/SUPERVISOR_TESTS_005.log)|36PASS,3.05s|
|[Final003+005 worker tests](../results/foundation_fp32_backward_005/preparation/WORKER_TESTS_003.log)|10PASS,29.14s|
|[Older A002/001/002 supervisors](../results/foundation_fp32_backward_005/preparation/LEGACY_SUPERVISOR_TESTS_001.log)|46PASS,6.06s|
|[Remaining tests/CPU regression](../results/foundation_fp32_backward_005/preparation/REMAINING_CPU_TESTS_001.log)|115PASS,4optimizer tests deselected,1historical warning,52.44s|
|Independent fresh supervisor invocation|36PASS,3.03s|
|Independent fresh worker invocation|10PASS,29.39s|

Worker10 overlaps the115-suite; **197unique tests/ cases passed**, not207 or more.
The narrower worker suite was repeated after the final005changes; unrelated
unchanged regressions were not rerun unnecessarily. These are tests/ coverage;
historical experiment test directories were not rerun. The four tiny optimizer
tests were intentionally excluded to obey the user. No optimizer step occurred.
The retained fork-after-Torch warning concerns an older test's supervisor;005
requires a single native parent thread before timer/fork. The historical002
combined-suite twoFAIL evidence is preserved, not silently replaced by split PASS.

CPU-only preflight recomputed both FP64 oracles/all six gradients, matched original
fixtures and byte-copied001CPU_ORACLES.pt. torch.cuda.is_initialized=False.
[Final-source full worker](../results/foundation_fp32_backward_005/preparation/CPU_FULL_WORKER_003/SUMMARY.json)
uses the actual005 CLI and production finalizer with mocked CUDA/native/FLA:
two regimes×two repeats,9witness files with checked paths/SHA/content/order,
76comparisons(48gradient-oracle+16output/state+12repeat),48norm events,
4timing cells×5samples and owned[]. Timing values are CPU mock serialization
evidence, **not GPU latency**. Earlier001/002preparation versions are retained
but are not substituted for final-source binding.

Save/journal failure fixtures stop before backward and yield HARNESS_LOGGING_FAIL;
their raw errors/stdout/stderr are retained. Full saved-file audit verifies all
source/cache/witness hashes, event scope/count/order and absence of GPU claim.
See [preparation audit](../results/foundation_fp32_backward_005/preparation/PREPARATION_AUDIT_004.json),
[CPU evidence manifest](../experiments/FOUNDATION-FP32-BACKWARD-005/CPU_EVIDENCE_SHA256.json).

## Defects found and fixed before freeze

The new parent initially could lose final summaries on finish/read/write errors
and unconditionally disarm the timer with remaining owned identities. This was
identified in read-only review **before GPU and before source freeze**.005now
shares a finalizer between real and CPU parents: retain primary error, catch
finish/read/reconcile/save failures independently, use the already-open emergency
fd, never convert logging failure into PASS. It cannot normally exit/disarm while
owned processes remain; forced failed cleanup retains terminal guard124. Tests
verify unrelated processes survive. Old runtime files remain untouched.

A second pre-freeze issue: arming the watchdog creates two untracked logs before
Git verification, so a blanket clean-status assertion would reject itself.005
allows exactly the newly owned run001parent.jsonl/HARD_DEADLINE.jsonl entries;
all tracked changes/unrelated files/unexpected run files are rejected. Metadata
records actual dirty state separately from clean frozen inputs. No broad ignore.

CPU finalization fault tests cover finish-log failure, invalid JSON, both final
snapshot failures, registry retirement/pending alarm, late output, owned descendant
settlement, no retry, prefix/preworker deadline and foreign-process isolation.
No old frozen test or dependency was edited to obtain PASS.

## Status and owner decision

| Item |005 status |
|---|---|
| PREPARATION |PASS_PRE_RUN, independently source-bound|
| CACHE_SEED |CPU_VERIFIED,67groups/9tuning records; no runtime hits measured|
| CUDA_INTAKE |NOT_TESTED|
| FP32_FORWARD |INHERITED_VALIDATED_A002|
| FP32_BACKWARD /GRADIENTS |NOT_TESTED on GPU|
| GPU_MEMORY /STEADY_TIMING |NOT_TESTED|
| BF16 |NOT_TESTED|
| OVERALL_PRIMITIVE_GATE |PARTIAL|
| GPU campaign claim/run001 |Absent|

Proposed execution package is ready to present for **separate explicit owner
confirmation of exactly one600s campaign** bound to manifest
`1d86253a336d2230ce85f94b1335100ea85a512c1e80ec5c878335d31c209320`.
Do not execute until that later instruction exists. Only then record it outside
Git/private-cache directories and use the frozen proposed command. No config
flip, retry, BF16, Gate004, training, optimizer, cloud or push follows automatically.

**GPT-6:** source5b86069/map325 independently PASS_PRE_RUN; originalFP32scope and
600/570/590/512MiB/1024MiB contract frozen. New545-file cache preserves all keys;
1356history and old caches intact. CPU actual-worker/journal/finalizer/lifecycle
qualified, including pre-freeze error-path corrections. Execution manifest above
awaits owner approval. Zero005GPU campaigns/gradient measurements; primitivePARTIAL.
