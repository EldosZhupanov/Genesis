# FOUNDATION FP32 BACKWARD 002 — CUDA-first qualification

2026-11-22. **PARTIAL; first blocker: harness logging TypeError before backward.**
One authorized campaign consumed. No GPU retry, BF16, optimizer, training, Gate004,
cloud or push. A002 forward evidence remains inherited and unchanged.

## Status and scope

| Item | Result | Evidence limit |
|---|---|---|
| CUDA_INTAKE | PASS | Native CUDA APIs, correct UUID/SM89, exact bytes logged |
| FP32_BACKWARD | NOT_TESTED | No backward/autograd call reached |
| GRADIENTS | NOT_TESTED | Zero gradient tensors, no six-gradient comparison |
| MEMORY | PARTIAL | Observed forward path within limits; backward memory unknown |
| CACHE_REUSE | PASS | Five verified inherited CUBIN disk hits |
| STEADY_TIMING | NOT_TESTED | No warmup/repeated latency cells reached |
| TELEMETRY_COMPLETENESS | PARTIAL | Two successful post-worker snapshots only |
| BF16 | NOT_TESTED | Outside this campaign |
| OVERALL_PRIMITIVE_GATE | PARTIAL | Full A/B models remain NO-GO |

Raw `SUMMARY.json` uses the coarse phase label `FP32_BACKWARD: FAIL` and reached-path
`MEMORY: PASS`. Both are preserved verbatim; the report scopes memory qualification
as PARTIAL because backward never executed. This identifies the worker phase at exception, not an executed
backward or numerical GDN failure. [Derived interpretation](../results/foundation_fp32_backward_002/EVIDENCE_STATUS.json)
records NOT_TESTED and engineering `NO-GO_HARNESS_LOGGING` separately.

## Provenance and pre-run work

Branch `research/foundation-fp32-backward-002`, source freeze
`132a8bb3edaaf6372d6e562882481f722c895b23`, independent approval/execution commit
`d34b3e3`, raw freeze `a5ed971`. Exact sources/config/dependencies were bound before
GPU execution: [protocol](../experiments/FOUNDATION-FP32-BACKWARD-002/PROTOCOL.md),
[configuration](../experiments/FOUNDATION-FP32-BACKWARD-002/CONFIG.json),
[review](../experiments/FOUNDATION-FP32-BACKWARD-002/PRE_RUN_REVIEW.json).
Source-map SHA256: `fbd6a95a74500d880dc6f3b23386f1c3a2e2904055c514faeb5dc77599074e8c`.
Independent review verified 85 source hashes, 1131 historical files, 462 original
cache files and 456 old private-cache files. The private seed contained 56 complete
binary groups; 392 absolute child paths were translated in its new copy only.
FLA/einops RECORD checks covered 405/31 files, with pinned wheel hashes preserved.

Official FLA 0.6.0 generic Triton, revision
`413ad2c655ece57b94bc9ddc51fdbd43cf09d984`, Torch 2.13.0+cu130,
Triton 3.7.1, NumPy 2.5.4, einops 0.8.2. No dependency/kernel updates.
The immutable numerical worker was reused from FP32-001; only the new supervisor
and intake bindings changed. B1/T64/H2/K=V32, nonzero initial state, beta ranges
(0.1,0.9)/(0.1,1.9), original two FP64 oracles and tolerances stayed frozen:
gradient atol 2e-6, rtol .02 AND relative-L2 <= .02; forward/state atol 5e-4,
rtol .003. No tolerances were fitted after execution.

13 new CPU supervisor tests passed in 2.20 s; independent combined new/immutable
supervisor tests: 26 PASS in 2.99 s. They covered deadlines, late exits, readable
stdout, delayed observation, ownership, cleanup and telemetry isolation. They
**missed the actual worker save/emit integration defect**. This was our engineering
and review error; it could have been detected without spending a GPU attempt.

## What actually executed

Parent stayed stdlib-only before fork and spawned one owned worker PID 292917.
CUDA initialized and verified intake before FLA import. No external NVIDIA query
blocked worker creation. A cached FP32 chunk forward executed for the first beta
case; its output/state file was saved. Logging that witness then raised:

```text
TypeError: append() got multiple values for argument 'path'
```

`tools/foundation_fp32_backward001.py`: save (line 157) calls
`emit('witness', path=...)`; emit (line 150) forwards the positional event-log path
and payload `path` into `foundation_cuda_diagnostic.append(path, source, stage,
**values)`. Python rejects the duplicate argument before the journal entry.
The call was made from forward save at line 203, before any `backward_begin`.
This is not evidence of CUDA OOM, SM89 incompatibility, JIT failure or numerical
mismatch. Zero backward calls, zero gradients, zero registered witnesses and zero
steady-timing cells. The second beta case was not reached.

## Measured environment, resources and cache

| Measurement | Observed value |
|---|---:|
| GPU | NVIDIA RTX 4050 Laptop, SM89 |
| UUID | 462b4d1e-8acd-8721-7759-470ae5e4bc33 |
| Native driver/runtime API integers | 13010 / 13000; all return codes 0 |
| CUDA total | 6,438,780,928 bytes |
| Intake CUDA free | 5,318,377,472 bytes (5072 MiB) |
| Intake allocated/reserved | 0 / 0 bytes |
| Lifetime peak allocated | 173,568 bytes (0.16552734375 MiB) |
| Lifetime peak reserved | 2,097,152 bytes (2 MiB) |
| Final/minimum sampled CUDA free | 5,104,467,968 bytes (4868 MiB) |
| Outer launch | 20.02 s |
| Worker elapsed | 17.031720395 s |
| Watchdog / parent final elapsed | 19.398258622 / 19.405420361 s |
| Owned remaining / cleanup errors | [] / [] |

Reached allocations and sampled free respected 512 MiB additional allocated and
1024 MiB remaining free; the campaign respected 300 s. These observations cover
only the reached cached-forward path. They do not qualify backward/autotuner peak
memory, and sampled free is not continuous monitoring of other workloads.

Five compiler-entrypoint returns were verified inherited CUBIN hits, zero cold
misses. Their summed cache-load/compiler-call wall time was 0.13278884699684568 s;
this is **not kernel latency, backward compilation time or a speedup**. The
post-worker device query reported driver release 591.62 and 5920 MiB free;
post thermal snapshot was 54 C, SM 210 MHz, memory 405 MHz, 3.63 W. Driver release
and CUDA API version are different quantities. No thermal data was collected
concurrently with operators, so performance metadata remains PARTIAL.

## Independent post-run audit

[Raw audit](../results/foundation_fp32_backward_002/CPU_RAW_AUDIT.json) and
[independent review](../results/foundation_fp32_backward_002/INDEPENDENT_RAW_REVIEW.json)
verified the 20-file raw manifest and preservation maps. No GPU replay occurred.
One saved file was absent from the witness journal because of the error:
`run001/witnesses/fp32_T64_unit_nonzero/repeat0/forward.pt`, SHA256
`39b32c8713b42d61790d98f7fe924f9951048aa67d23c55b0c90d56ab33fccc6`.
A separate, explicitly **post-freeze forensic CPU audit** compared it against both
original FP64 scan and triangular oracles. Maximum output error
9.504596360733475e-5, state error 9.158330362310507e-5, maximum tolerance ratio
0.16336010471905232: PASS for this file only. The journal was not backfilled;
this is neither preregistered witness coverage nor a gradient result.
See [forensic artifact](../results/foundation_fp32_backward_002/UNJOURNALED_FORWARD_AUDIT.json).

## CPU-only repair and decision

A new, uninstalled [logger proposal](../tools/foundation_eventlog_repair_proposal.py)
uses positional-only routing arguments, preserves payload `path`, and rejects
reserved envelope fields. Eight regression tests reproduce the original failure,
exercise the actual save/emit chain, and execute the actual frozen worker with
all CUDA/FLA operations replaced by CPU mocks. Independent 8 PASS in 5.96 s;
own 8 PASS in 5.84 s. The mock produced four gradient-pass events, nine witnesses
and four timing cells **only as plumbing coverage**, not GPU evidence. Frozen
worker, protocol and raw data were not repaired in place and no GPU retry occurred.

Final CPU validation retained all attempts in
`results/foundation_fp32_backward_002/preparation/`:

- Initial full suite excluding the separately tested logger file: **208 PASS,
  5 SKIP, 2 FAIL, 40 warnings in 113.68 s**. Historical A002 `test_config_and_import`
  assumes Torch was never imported; `test_pending_alarm_after_reap_has_no_stale_pid`
  also failed its owned-process assertion. This does not establish that the latter
  failure is caused by import order or resolve all signal-timing risks.
- The unchanged historical A002 file in a fresh process: **20 PASS in 2.84 s**.
- All remaining files including new logger regressions, in a separate process:
  **198 PASS, 5 SKIP, 25 warnings in 50.77 s**. Thus every collected test is covered
  by the passing split invocation (218 PASS / 5 SKIP); this does not erase the
  failing combined invocation.

Fork-after-Torch deprecation warnings remain a real test-isolation finding.
The actual campaign parent stayed stdlib-only before fork. No frozen test was
changed or weakened. Exact split commands, both CPU-only:

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q tests/test_foundation_kernel003_a002.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q --ignore=tests/test_foundation_kernel003_a002.py
```

Next: a fresh version/claim binding the reviewed logger, actual-worker CPU-mock
integration before freeze, independent exact-source review and separate campaign
authorization. Keep the same math, tolerances, limits and FP32-only scope. Do not
start BF16/full A/B models/Gate004 until their preceding qualifications pass.

## Replay policy and GPT-6 handoff

Do not rerun a consumed GPU claim. Read-only CPU evidence commands:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B tools/audit_foundation_fp32_backward002.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B tools/audit_fp32_002_unjournaled_forward.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q tests/test_foundation_eventlog_repair_proposal.py
```

The immutable protocol/source retain the original launch command; it is not a
permission to replay GPU execution. Raw evidence: [directory](../results/foundation_fp32_backward_002/README.md).
**GPT-6:** CUDA-first correction worked, but our logger blocked backward. No GPU
gradients or latency exist. Cache hits and reached-path memory are measured;
full memory/primitive qualification remains PARTIAL. Repair is CPU-verified only.
