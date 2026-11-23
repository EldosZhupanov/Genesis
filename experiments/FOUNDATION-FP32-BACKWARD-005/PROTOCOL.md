# FOUNDATION-FP32-BACKWARD-005 — prospective FP32 qualification

Preparation2026-11-23; basecba69995476735b740f5d08b16ad4640fd5d34c2.
**CPU preparation only. No GPU campaign authorized yet.**
Independent PASS_PRE_RUN establishes preparedness, not owner permission or GPU PASS.
Historical protocols/results/claims/caches are immutable. The new contract does
not retroactively modify003 or004. Research basis: audit004/nextsteps004.

## Question and falsification

Can the official pinned FLA generic Triton chunk GDN return correct FP32 output,
state and all six gradients on RTX4050 SM89 for the two original beta regimes,
within a600s absolute campaign and unchanged memory/numerical limits?
Failure is any finite/shape/value/gradient/repeatability/dependency/device/memory
violation. Timeout is PARTIAL, not a proven numerical/kernel incompatibility.
No architectural superiority, quality improvement or novelty is tested.

## Frozen mathematical scope

Use the unchanged001 numerical worker through003 reviewed journal and005 runtime
path binding. Key-by-value state:
`D=alpha*Mprev; M=D+beta*k*(v-k^T*D)^T; o=q^T*M`.
Inputs B1,T64,H2,K32,V32, chunk64; FP32; nonzero h0[B1,H2,K32,V32].
q/k L2-normalized in frozen fixtures. log(alpha) in[-.05,-.001]; original beta
ranges(0.1,0.9)/(0.1,1.9). No internal beta sigmoid or negative-eigenvalue mapping;
values are supplied externally. scale1, state_v_first=False,
output_final_state=True; internal QK normalization off; variable-length fields
absent. Official FLA/Triton source and parameterization are unchanged.

Original fixtures from FOUNDATION-KERNEL-003/preflight:
`fp32_T64_unit_nonzero.pt`, `fp32_T64_negative_nonzero.pt`.
Exact SHA256 in SOURCE_SHA256.json; CPU_ORACLES.pt is byte-copied from001.
Two independent FP64 CPU oracles: sequential scan and triangular chunk solver.
CPU preflight independently recomputes all six gradients and checks original
fixtures/oracles; it is not GPU evidence. Fixed original data, no additional
seeds or stochastic model comparison. Sample count4backwards=2regimes×2repeats.

Objective: `mean(output.float()**2)+mean(final_state**2)`.
Gradients q,k,v,log_alpha,beta,initial_state; finite and nonzero required.
Both repeats independently compare output/state and every gradient to BOTH CPU
oracles. Also compare the six gradients across repeats; report bitwise equality
without requiring it as a replacement for tolerance checks.

Unchanged tolerances: output/state atol5e-4,rtol0.003; gradients atol2e-6,rtol0.02
AND relative-L2<=0.02. No fitting or relaxation after observing results.

## Pinned dependencies and cache

Torch2.13.0+cu130, Triton3.7.1, official fla-core0.6.0
revision413ad2c655ece57b94bc9ddc51fdbd43cf09d984, einops0.8.2, NumPy2.5.4.
Frozen FLA/einops wheel SHA256 and extracted RECORD checks inherited and repeated;
installed Triton inspected source/RECORD and saved revision evidence verified.
Do not update dependencies, driver, CUDA or official kernels.

Private cache `~/.cache/genesis/foundation_kernel_003_deps/triton_fp32_backward005_run001`.
67 reviewed complete groups, all specialization hashes preserved;9completed
autotune JSONs preserved byte-for-byte at the SAME tuning-directory keys.
545files =67×8groupfiles+9autotune files. Only67group-index JSONs rewrite469
absolute child paths to the new private cache; all other bytes must equal003.
Exclude the helperSO and3unfinished WY IR files. No deduplication by CUBIN SHA.
CACHE_SEED.json records source and destination hashes/membership/exclusions.
All old cache bytes must remain unchanged. An incomplete previous compiler call
is not resumed or credited as a completed compile. New compilation/autotuning
may be necessary despite existing binaries; selected launch is not proved by a
compiler return. Keep hit/miss durations distinct from runtime measurements.

Environment unchanged: FLA_DISABLE_BACKEND_DISPATCH=1, FLA_TILELANG=0,
FLA_GLUON=0, FLA_USE_TMA=0, FLA_USE_FAST_OPS=0, TRITON_F32_DEFAULT=ieee,
FLA_CACHE_MODE=disabled. This disables FLA shortcuts, not supported Triton disk
autotune results. Preserve environment/source keys; do not synthesize tuning
results. Runtime CUDA availability is checked only in the future approved worker.

## Resource contract and supervision

Whole campaign<=600s; work cutoff570s; all owned-process cleanup by590s;
cooperative worker check560s. Remaining time is reserved for bounded cleanup and
durable summary. Time origin is module ENTRY, including authorization/dependency/
hash/Git checks, commands, startup and finalization.250ms startup reserve is an
allowance for interpreter startup before ENTRY, not an observed exact external
process-start timestamp. No hard real-time OS scheduling guarantee is asserted.

Arm the owned single-native-thread supervisor immediately after small config/
authorization reads and BEFORE potentially slow dependency/hash/Git checks.
Subtract prefix elapsed from relative timer deadlines; never reset600s on worker
creation. Hard emergency deadline remains before600, including final writes.
All external commands have bounded waits; no blocking NVIDIA request before CUDA.
Optional post-worker telemetry may run only when its own command/cleanup fits
before590s. Telemetry failure reduces metadata completeness; true CUDA/OOM/
numerical/JIT/memory failures remain primary. Never signal unrelated processes.
Registry retirement and pending alarm handling preserve the003 single-native-
thread invariant; bounded cleanup pins the leader until descendants settle.

Additional PyTorch peak allocated<=536870912B (512MiB), relative to intake baseline;
remaining native CUDAfree>=1073741824B (1024MiB). Observe allocated/reserved and
CUDAfree separately before assertions. Independent native Driver/Runtime APIs
are checked at intake/final; intermediate samples use torch.cuda.mem_get_info
(CUDA runtime wrapper). No continuous native sampling or cap extension is claimed.
Original static estimate403850240B includes82944Bpayload+1114112Bworkspace/adjoints+
268435456BL2flush+134217728Breserve; margin133020672B. This is NOT a measured
backward lifetime bound. Per-process allocator cap and sample guards remain;
unobserved external allocations may reduce free between samples.

Audit004 scenarios85.749/208.761/569.597s are conditional planning estimates with
unknown later specializations and unvalidated reverse-cumsum proxies.600s does
not guarantee completion. Stop at the first blocker; do not retry, resume or use
unspent seconds under a new process/claim. One unique claim/run001 only.

## Execution authorization and freeze

CONFIG.json permanently has execution_authorized=false for this preparation.
Do not flip it after source-bound review. GPU execution instead requires a NEW
external owner-authorization record binding EXECUTION_MANIFEST.json SHA256,
experiment, one campaign and all600/570/590/512MiB/1024MiB limits. It must contain
the explicit subsequent owner instruction. Preparation creates NO such approval
and NO CAMPAIGN_CLAIM.json. Missing/mismatched approval refuses before worker,
CUDA/NVIDIA or claim creation. An approval record is a recorded instruction,
not a cryptographic claim about the owner's identity.

SOURCE_SHA256.json binds runtime/config/protocol/logger/math/fixtures/source
closure; source commit is committed before independent review. PRE_RUN_REVIEW.json
must bind that exact map and contain independently obtained PASS_PRE_RUN.
EXECUTION_MANIFEST.json then binds map, config, review and private-cache manifest.
Execution requires clean Git and descendant of the reviewed source commit.
Because the watchdog is armed before heavy preflight, Git may contain exactly
its two owned new startup logs(parent.jsonl/HARD_DEADLINE.jsonl); all other dirty
entries, including unexpected run files, are refused. Runtime metadata records
that literal dirty state separately from clean frozen inputs. No broad Git ignore
or exclusion of preexisting changes is permitted.
No old claim may be reused. Existing output/claim refuses execution without retry.
Any post-freeze source/config change needs new review and new manifest.

## Ordered future GPU stages — NOT run during preparation

1. Native CUDA-first intake verifies UUID462b4d1e-8acd-8721-7759-470ae5e4bc33,
   nameRTX4050, SM89, driver/runtime status, exact free/total and allocator bytes.
2. FP32 chunk forward, first beta regime; journal+hash witness.
3. FP32 backward; save all six gradients; compare to both CPU oracles; finite/
   nonzero checks. Second repeat; repeatability checks.
4. Second beta regime, same two repeats and complete checks.
5. Lifetime memory qualification; only after correctness PASS,2warmup+5samples for
   forward/backward in both regimes. CUDA synchronization/events; new compilation
   during steady samples invalidates that steady timing cell.
6. Final native/allocator memory, owned cleanup, raw errors, summaries and statuses.

Logger failure is HARNESS_LOGGING_FAIL, never a false GPU PASS. Preserve original
exception/stdout/stderr/witness bytes; do not reconstruct missing events as fact.
48gradient-oracle comparisons,16output/state comparisons,12repeat-gradient checks;
9witness files and4timing cells expected if complete. Timing samples are not
independent model replications. CPU mocks label every event CPU_MOCK_NOT_GPU.

## Preparation checks and final classification

CPU-only full actual005 entrypoint under mocked CUDA/FLA, both beta regimes/two
repeats/all6gradients/bothoracles, content/SHA/order checks and timing serialization.
Negative save/journal/serialization tests, CUDA-first intake validation, deadline
prefix/preworker checks, stale-PID/pending-alarm/descendant/foreign-process/no-retry
tests. Torch CPU and fork/lifecycle suites run in separate fresh processes.
Preserve all earlier failed combined-suite evidence; tests do not rewrite it.

The new005 shared finalizer catches finish-log/read/reconcile/snapshot failures
separately, retains the first error and writes witnesses to the already-open
emergency fd. It never restores the alarm or exits normally while owned identities
remain. Unsettled cleanup signals only registered pinned groups and retains the
terminal hard guard. Deliberately failed cleanup must end in terminal124, not a
false completed PASS. Independent CPU tests cover invalid JSON, finish-log and
both final snapshot failures, plus owned/unrelated process isolation.

Preparation: PASS_PRE_RUN or NO-GO_PRE_RUN, with exact independent review.
GPU statuses remain NOT_TESTED; inherited FP32 forward is INHERITED_VALIDATED_A002.
Even future full FP32 PASS leaves OVERALL_PRIMITIVE_GATE=PARTIAL/BF16=NOT_TESTED.
No BF16, modelsA/B, Gate004, training, optimizer, cloud or push is authorized here.
