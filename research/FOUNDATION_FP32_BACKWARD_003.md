# FOUNDATION FP32 BACKWARD003 — logger integrated, backward JIT deadline

2026-11-23. **PARTIAL. One authorized GPU campaign completed in281.18s.**
The logger defect was corrected in new003, and the actual worker passed full CPU
mock integration. GPU forward save/journal/hash worked. The first GPU backward
entered compilation/autotuning but did not return before the absolute work cutoff.
**Zero GPU gradient tensors; FP32 backward qualification remains unproved.**
No retry, BF16, neural training, optimizer steps, model A/B, Gate004, cloud or push.

## Evidence statuses

| Item | Status | Scope |
|---|---|---|
| CUDA_INTAKE | PASS | Native CUDA APIs, expected UUID and SM89 |
| LOGGER_INTEGRATION | PARTIAL | Full CPU mock PASS; actual GPU forward witness PASS; later GPU logging not reached |
| SUPERVISOR | PARTIAL | Bounded lifecycle/cleanup PASS; campaign completion incomplete |
| FP32_BACKWARD | NOT_TESTED | Call entered, no completed return or qualified result |
| GRADIENTS | NOT_TESTED | No six-gradient witnesses/comparisons |
| MEMORY | PARTIAL | Pre-backward samples only; no final lifetime observation |
| CACHE_REUSE | PASS |10 verified inherited disk hits |
| STEADY_TIMING | NOT_TESTED | Correctness never completed |
| TELEMETRY_COMPLETENESS | PARTIAL | Two successful post-worker snapshots only |
| OVERALL_PRIMITIVE_GATE | PARTIAL | Even FP32 success would still require separate BF16 qualification |
| BF16 | NOT_TESTED | Not authorized in003 |

Raw `SUMMARY.json` has LOGGER_INTEGRATION=NOT_TESTED because the killed worker
produced no final summary. It is preserved unchanged. The scoped derived status
above uses the one journaled GPU forward file plus CPU-only evidence, not an
invented full-GPU logger PASS. Raw SUPERVISOR=PARTIAL is also retained; successful
resource enforcement and cleanup do not imply completed backward.
See [derived statuses](../results/foundation_fp32_backward_003/EVIDENCE_STATUS.json).
A002's full FP32 forward matrices remain INHERITED_VALIDATED_A002, not rerun here.

## Source, environment and unchanged mathematics

Branch `research/foundation-fp32-backward-003`, basef02959458e7c7f1417cd401b71b944493697030d.
Source freeze8e547fad5c380a0380c71c64f7ef2c7b0e17cee8; independent approval/execution
af08adc; raw freeze68d6750. [Protocol](../experiments/FOUNDATION-FP32-BACKWARD-003/PROTOCOL.md),
[config](../experiments/FOUNDATION-FP32-BACKWARD-003/CONFIG.json),
[source-bound approval](../experiments/FOUNDATION-FP32-BACKWARD-003/PRE_RUN_REVIEW.json).
193 source/data hashes plus source-map hash194 were independently verified before
GPU. Source-map SHA2564fb6d143e1ae643397401a675bec4ba0841ba20327ab3d3bcd1a00c56ef08fbb.
1186 historical files,462 original-cache,456 private001 and457 actual private002
files remain unchanged, including original001/002 claims and raw negative results.

RTX4050 Laptop SM89, UUID462b4d1e-8acd-8721-7759-470ae5e4bc33. Native CUDA
Driver API13010/runtime13000, return codes0. Driver release591.62 is a separate
NVIDIA field. Torch2.13.0+cu130, Triton3.7.1, NumPy2.5.4, einops0.8.2, official
FLA0.6.0 generic Triton revision413ad2c655ece57b94bc9ddc51fdbd43cf09d984.
405 FLA/31 einops RECORD entries and pinned wheel hashes verified. No dependency,
official kernel, model or frozen numerical-worker source was changed.

The immutable001 numerical body is reused with new runtime paths/logger. Same
B1/T64/H2/K=V32/chunk64/nonzero h0; beta(0.1,0.9)/(0.1,1.9), fixed original
fixtures, original objective mean(o.float()²)+mean(state²) and two FP64 CPU oracles.
Six gradients q,k,v,log(alpha),beta,h0, two repeats each regime. Gradient
atol2e-6,rtol.02 AND relativeL2<=.02; output/state atol5e-4,rtol.003, unchanged.
No Python GPU scan substituted for official kernels. Native device/write+fsync
preflight was separate context initialization, not a backward campaign result.

## Logger and lifecycle qualification before GPU

New runtime integrates `foundation_eventlog_repair_proposal.py`: positional-only
event-file routing, payload witness path retained, reserved envelope fields
protected. Witness entries require contained existing file and matching SHA256.
Save/journal/snapshot failures receive HARNESS_LOGGING_FAIL with first traceback;
no serialization error becomes numerical PASS. Inner worker summary is retained
separately if it completes. Actual-worker negative CPU tests inject both save and
journal failure, stop before backward and verify NO-GO/owned cleanup.

The historical alarm failure was **not dismissed as import-order noise**. A new
CPU audit reproduced a real race in both oldA002 and001: pthread_sigmask blocks
only its calling thread, so another unblocked thread can receive SIGALRM and let
Python interrupt between waitpid and owned.remove. Both leave a reaped PID in
owned under the controlled multithread counterexample. In a single-thread parent,
pending delivery occurs after owned retirement. New003 checks native task count
via /proc/self/task before timer construction and every fork; parent stays
stdlib-only. Multithread parents are refused before creation. This does not make
the old supervisor generally multithread-safe. Cleanup covers owned PGID members,
not deliberately escaped sessions. [CPU risk audit](../results/foundation_fp32_backward_003/preparation/ALARM_AUDIT_001.json).

Actual entrypoint CPU mock integration covered intake, both regimes/two repeats,
six gradients against both oracles, all9witnesses with content/SHA/order checks,
4timing cells, final reconciliation and owned cleanup. Every mock artifact/event
is CPU_MOCK_NOT_GPU. Independent tests in separate fresh processes:11supervisor
PASS1.27s and6worker PASS13.57s. Own final CPU validation:11supervisorPASS1.60s,
20historicalPASS3.09s, remaining200PASS/5SKIP/4DESELECT75.37s; total231PASS/5SKIP.
The4deselected legacy tiny-training tests contain optimizer steps and were excluded
to obey this task.25warnings from older fork tests remain recorded. The original
002 combined-suite208PASS/5SKIP/2FAIL remains unchanged; split tests alone were not
used as proof against the independently reproduced signal race.

## One campaign: measured sequence and stop

One claim/worker PID49410, execution commitaf08adc. The parent has no pre-worker
NVIDIA query. Native intake verified; first unit-beta forward completed and its
witness journaled at15.563249443s from module-entry campaign origin. Backward began
at15.578850484s. First synchronized forward-call wall1.148337521s includes initial
cache/setup overhead and is **not steady-state latency**. Negative-beta case and
both backward repetitions were not completed.

| Timing | Measured |
|---|---:|
| Outer process wall, GNUtime |281.18s|
| Final campaign elapsed, including prefix checks |281.067475370s|
| Final parent elapsed from supervisor construction |280.324021587s|
| Last unreturned compiler begin |273.886518808s|
| Absolute work cutoff |approximately280s|
| Worker group settled |280.254294683s from campaign origin|
| Worker cleanup interval |0.241270575s|
| Owned remaining / cleanup errors |[] / []|
| Emergency hard marker |empty|

First blocker: parent TimeoutError `Absolute supervisor/observation deadline`
during first backward JIT/autotuning. No completed backward, gradient tensors,
repeatability check or steady timing. No numerical mismatch, compiler exception,
unsupported-SM89 error or CUDA OOM is established by these logs. The watchdog
stopped only owned processes; there was no retry or use of remaining seconds.
Timestamping includes prelaunch checks; supervisor allowances subtract prefix
elapsed and keep250ms startup reserve within the unchanged300s campaign cap.

## Compilation and cache: estimate disproved

22compiler begins /21returns;10INHERITED_DISK_HIT and11COLD_MISS. Completed
compiler/cache-call wall254.93971487499925s, split into254.85948422099955s cold
compilation and0.08023065399970619s inherited call overhead.21specialization hashes
produced13distinct returned CUBIN hashes; returns are not21distinct algorithms.
Four `prepare_wy_repr_bwd_kernel` variants cost58.414623256,63.352159374,
64.449109258 and24.668024045s. A further compiler call was still incomplete.
**The130–170s planning estimate was optimistic.** This is compilation cost,
not measured backward latency or evidence that GDN inference is slow.

New private003 cache contains549files/67complete groups, including11new complete
groups matched to returned CUBIN hashes.4excluded files include helper/unfinished
artifacts; unfinished IR/PTX is not a reusable binary. Original caches are intact.
[Post-run inventory](../results/foundation_fp32_backward_003/POST_CACHE_INVENTORY.json)
is read-only structural evidence, not authorization for automatic reuse or rerun.

## Numerical evidence and memory limits

Exactly one journaled forward file, no orphan files. SHA256
39b32c8713b42d61790d98f7fe924f9951048aa67d23c55b0c90d56ab33fccc6.
Independent CPU scan/triangular comparison PASS: output maxabs
9.504596360733475e-5, state9.158330362310507e-5, maximum tolerance ratio
0.16336010471905232. No gradient errors/relativeL2 exist to report. All tolerances
are original; this single case does not replace inherited A002 matrices.

CUDA intake5318377472free /6438780928total bytes; allocated/reserved0/0.
Last saved pre-backward lifetime peak173568allocated /2097152reserved bytes,
at approximately15.57s. These are **not full campaign peaks**: the worker was
killed before final CUDA/allocator sampling. Final CUDAfree is absent.512MiB
additional allocated /1024MiB free runtime guards were configured, but backward
memory qualification is PARTIAL. Do not substitute pre-backward samples or
post-worker NVIDIA5920MiB free for final in-process CUDA measurements.

Static memory estimate403850240B includes256MiB autotuner L2flush,128MiBreserve,
82944Bpayload and1114112Bworkspace/adjoints. It left133020672B below512MiBcap;
it is an estimate, not a measured peak. No automatic cap increase occurred.
Both post-worker telemetry queries succeeded:57C/SM210MHz/memory405MHz/4.18W;
these snapshots do not describe conditions during operators or measure energy.

## Audits, limitations and next decision

[CPU raw audit](../results/foundation_fp32_backward_003/CPU_RAW_AUDIT.json) and
[independent review](../results/foundation_fp32_backward_003/INDEPENDENT_RAW_REVIEW.json)
verified19raw/194source/1186historical/462original/456private001/457private002 hashes,
one worker, cleanup and both forward oracles, with no GPU replay. Frozen CPU
comparator emits a requires_grad-to-scalar warning; recorded separately, not a GPU
failure. An initial read-only cache inventory used systemPython instead of .venv
and lacked Torch package metadata; its error is retained, then inventory passed
with the pinned interpreter. Neither observation changes the GPU first blocker.

[Next step](FOUNDATION_FP32_NEXT_STEPS_003.md): CPU-only audit of completed003
cache groups and remaining specialization costs before proposing any new campaign.
Do not repeat the whole cold campaign or promise completion in300s based on the
old estimate. Any next GPU run needs new ID/protocol/source-bound review and
separate authorization. Full models A/B, BF16, Gate004 and training remain blocked.

**GPT-6 handoff:** logger corrected and full CPU integration passed; actual GPU
forward journal/hash confirmed. Alarm risk reproduced and single-thread guard
verified. First backward did not return before JIT work deadline. No GPU gradients,
final memory or steady latency. Overall primitive PARTIAL; no architecture-quality
or performance advantage claim. All old results and new negative evidence retained.

Read-only CPU reproduction (never rerun a consumed GPU claim):

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B tools/audit_foundation_fp32_backward003.py
```
