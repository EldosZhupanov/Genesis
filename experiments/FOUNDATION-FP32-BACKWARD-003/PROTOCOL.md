# FOUNDATION-FP32-BACKWARD-003 — prospective protocol

2026-11-23. Base f02959458e7c7f1417cd401b71b944493697030d. One new claim/run;
001/002/A002, their claims/raw/checkpoints/dependencies/cache remain immutable.
No training, optimizer, BF16, full A/B models, Gate004, extra seeds, cloud or push.

## Scientific contract

Official pinned FLA0.6.0 generic Triton GDN on RTX4050 SM89 only. Reuse the exact
`foundation_fp32_backward001.worker` numerical body through new003 runtime paths.
Same two original fixtures, original FP64 scan + independent triangular oracles,
mean(output.float()²)+mean(final_state²), B1/T64/H2/K32/V32/chunk64, nonzero h0.
Beta externally parameterized (0.1,0.9)/(0.1,1.9), g=log(alpha)∈[-.05,-.001].
D=alpha*M; M=D+beta*k*(v-kᵀD)ᵀ; o=qᵀM in key-by-value orientation.
scale1/output_final_stateTrue/state_v_firstFalse; qk internal L2False,
beta sigmoidFalse/allow_neg_eigvalFalse (beta already external). No formula change.

Six gradients q,k,v,log(alpha),beta,h0, two backward repeats per case. Each repeat
must pass both CPU oracles, finite/nonzero tensor norms and repeat comparison.
Gradient atol2e-6,rtol.02 AND relativeL2<=.02. Output/state atol5e-4,rtol.003.
Bitwise repeat equality is descriptive, not a substitute for frozen tolerance.
No tolerance adjustment, output clipping, full forward sweep or Python GPU fallback.
BF16 configuration values inherited for hash continuity only; no BF16 execution.

## Runtime correction

Integrate the reviewed positional-only logger proposal; event-file and witness
path are distinct, payload path retained, envelope source/stage/pid/monotonic
reserved. Before a witness journal entry, validate containment under witnesses/,
file existence and SHA256. First logger/witness-save failure gets separate
HARNESS_LOGGING_FAIL with raw traceback and a durable emergency sidecar where
possible. Serialization errors cannot yield GO. Preserve inner inherited worker
summary separately, then write003 status. Unexpected escaped worker exceptions
retain their actual type/traceback; do not infer logger failure without evidence.
Every successful journal witness must have a file/hash; a complete PASS requires
all nine files and entries. Fault tests cover save failure and JSON/journal failure.

## Lifecycle risk and CPU qualification

The historical combined-suite alarm failure is reproducible: pthread_sigmask is
per-thread; another unblocked native thread can receive SIGALRM, allowing Python's
handler between reap and owned retirement. Both oldA002 and001 override have this
assumption. Keep their sources/failures unchanged. New003 refuses >1 native task
via /proc/self/task before timer installation and every execute/fork. Parent must
remain stdlib-only; no Torch/Triton/FLA or thread creation. In this binding regime,
SIGALRM stays pending until atomic owned retirement. This is not a claim that the
old implementation became multithread-safe.

CPU full-worker integration starts the actual003 entrypoint in an owned process,
with all CUDA APIs/FLA replaced by CPU mocks. Verify both regimes/two repeats,
six gradient names and both oracle comparisons, witness file content/hashes/order,
timing serialization, final summary/reconciliation and owned cleanup. All mock
events/files are explicitly labelled CPU_MOCK_NOT_GPU and cannot be GPU evidence.
Run Torch CPU integration and fork/supervisor tests in separate fresh processes.
Actual003 tests cover pending alarm, stale-target refusal, native-thread rejection,
leader exit before descendants, live descendants, unrelated survival, readable
stdout/late observation/timeout and absolute deadlines. A separate CPU alarm audit
must reproduce the old risk, show single-thread retirement and003 multithread
refusal; split-test PASS alone is insufficient. Cleanup covers owned process-group
members retaining that PGID, not deliberate setsid-escaped workloads.

## Dependencies/cache/resources

Same wheels/revisions/installed RECORD checks: FLA0.6.0 rev
413ad2c655ece57b94bc9ddc51fdbd43cf09d984, Torch2.13.0+cu130, Triton3.7.1,
NumPy2.5.4, einops0.8.2. Backend environment identical to002. No installs/updates.
Verify462 original cache hashes,456 original001 private hashes and002 cache bytes.
Seed a new private003 cache from complete reviewed originalA002 groups only;
relocate group child paths in the new copy. Exclude unfinished IR/PTX/source and
old helper .so. Returned inherited CUBIN SHA must match reviewed manifest.
Autotune hints are not correctness evidence. Cold versus inherited hit reported.

Additional allocated<=536870912B (512MiB), CUDAfree>=1073741824B (1024MiB).
Static bound403850240B=385.1416015625MiB includes82944B payload,1114112B
workspace/adjoints,268435456B L2 flush and134217728B allocator/safety reserve;
126.8583984375MiB remains below cap. Reserved tracked separately; allocator guard
512MiB is separate from device free, native API allocations and driver state.
Initial free requires1GiB+512MiB+128MiB allowance. Lifetime peaks never reset after
intake; exact CUDAbytes/allocated/reserved saved before assertions. Sampled free
is not continuous monitoring of other users' allocations. Full memory PASS needs
both-regime correctness completion and final lifetime observation.

Estimated13–14 remaining FP32 specialization candidates ~130–170s based on earlier
partial compilation history, not measured success or a guarantee. Whole campaign
<=300s including parent startup/checks/child creation/commands/cleanup/finalization.
Timestamp at003 module entry; subtract elapsed prefix from supervisor allowances,
keep250ms additional startup reserve. Work cutoff280s, worker cooperative270s,
cleanup288s, terminal guard before300s. No retry/budget extension/claim reuse.
Before GPU: canonical write+fsync and actual CUDA device/native intake preflight,
CPU tests/oracles, source/config/fixture hash freeze, independent PASS_PRE_RUN.

## One permitted GPU sequence and decision

CUDA-first native UUID/SM89/API/freebytes intake; no blocking NVIDIA gate.
Chunk forward/backward first beta, all six gradients vs both CPU oracles, then
second beta and repetitions; finite/nonzero/relativeL2 and repeat checks; memory.
Only after correctness PASS:2warmup +5steady repeats for forward/backward percase.
Compiler/cache-call duration separated from synchronized wall/CUDA event timing;
no new specialization allowed in measured samples. Final-state transfer is already
part of recorded witness costs, not a standalone optimized model benchmark.
External telemetry only bounded post-worker; ordinary failure reduces performance
metadata completeness, cannot erase numerical PASS. Clocks/thermals during operators
remain unknown even if post snapshots succeed. Cleanup/deadline errors remain fatal.

Stop on first blocker; preserve raw error/witness, settle only owned groups. No
automatic retries or use of leftover time. Independent CPU recomputation of raw
witnesses after run. FP32_GATE GO needs both cases*2repeats*6gradients, all9witnesses,
4timingcells, native intake, logger, memory and supervisor PASS. Overall primitive
stays PARTIAL and BF16NOT_TESTED even if FP32_GATE GO. No full model gate launch.
