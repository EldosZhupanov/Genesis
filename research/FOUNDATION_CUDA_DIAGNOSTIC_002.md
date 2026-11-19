# FOUNDATION CUDA DIAGNOSTIC002 — result

2026-11-19. **Diagnostic completed; old readiness failure reproduced in3/3 fresh
processes.** CUDA reports5072MiB free,48MiB below the unchanged5120MiB minimum.
Stage-matched NVIDIA reporting gives5840MiB for the same UUID. No model/kernel test,
large allocation,training or package installation was performed.

## Provenance and protection

Branch `research/foundation-cuda-diagnostic-002`,base4cee8e4. New source and
[prospective protocol](../experiments/FOUNDATION-CUDA-DIAGNOSTIC-002/PROTOCOL.md)
frozen at **2f537bb**; raw evidence/analysis retained at **7e98c3f**.
[Pre-run review](../experiments/FOUNDATION-CUDA-DIAGNOSTIC-002/PRE_RUN_REVIEW.json)
approved the repaired process cleanup,deadlines,raw retention,UUID matching and API
windows. All435 protected historical files,including gate001/model source,
protocols,raw data and checkpoints,are unchanged. No push.

The new instrument is [foundation_cuda_diagnostic.py](../tools/foundation_cuda_diagnostic.py).
It uses stdlib orchestration and three sequential measurement Python processes
with explicit import/availability/init/memory stages. Each stage is flushed and
fsynced before its external NVIDIA snapshot/acknowledgment. External readings
are adjacent in time,not atomic simultaneous measurements. Before-child and
after-exit observations are separate from observations inside the worker.

## Previous failure: exact code path

At gate001 sourcef93b7ce,torch and local model definitions were imported first,
then CPU threads/TF32 flags configured. `cuda.is_available()` and a device object
preceded `mem_get_info()` at line95. Line96 raised before recording its exact
bytes. Neither model construction nor FLA import was reached. The old logger's
stage name mentioned FLA even though no FLA import occurred.

Installed torch source shows that availability can call cudaGetDeviceCount/cuInit
while `torch.cuda.is_initialized()` staysFalse. `mem_get_info()` can trigger
PyTorch lazy initialization and wraps cudaMemGetInfo. Those source paths alone
did not establish a memory cost. The new instrument inserts explicit init to
separate the flags/stages; it is a diagnostic,not a byte-identical replay of the
old worker. [Installed-source hashes](../experiments/FOUNDATION-CUDA-DIAGNOSTIC-002/LOCAL_SOURCE_REVIEW.json)
are retained.

## Exact measured memory

| Fresh process | CUDA free bytes | CUDA total bytes | Allocated / reserved bytes | Below5120MiB |
|---|---:|---:|---:|---:|
| trial01 |5,318,377,472|6,438,780,928|0 /0|50,331,648bytes =48MiB|
| trial02 |5,318,377,472|6,438,780,928|0 /0|50,331,648bytes =48MiB|
| trial03 |5,318,377,472|6,438,780,928|0 /0|50,331,648bytes =48MiB|

CUDA free5072MiB,total6140.5MiB. In every trial,subsequent direct
`cuMemGetInfo_v2` and `cudaMemGetInfo` returned exactly the same byte counts as
PyTorch,with success status0. These native reads use the same initialized
process/context,so they are independent wrapper checks,not independent hardware
or accounting-system measurements.

`nvidia-smi` reported free5920MiB/used0 through explicit init and the stage
immediately before mem_get_info. After the first mem_get_info,all three trials
reported free5840MiB/used81MiB until exit,then free5920MiB/used0 again. These are
integerMiB readings,not byte-precision measurements. The observed free decrease
is80MiB;the used field rises81MiB,so do not turn displayed differences into exact
physical-allocation accounting.

For the matched UUID/stage,external free is6,123,683,840converted bytes and the
comparison is **5840−5072 =768MiB =805,306,368bytes** from displayed values.
Total-memory discrepancy0.5MiB is consistent with display resolution and cannot
explain that768MiB free-memory disagreement. Earlier pre-query5920 versus later
CUDA5072 yields848MiB,but that unpaired comparison mixes the80MiB stage change
with the768MiB same-stage API discrepancy.

The complete [51-row stage table](../results/foundation_cuda_diagnostic_002/analysis001/MEMORY_BY_STAGE.csv)
retains missing CUDA fields as empty,not invented zero/free counts. For all trials:

| Stage | torch initialized flag | CUDA free/total | NVIDIA free/total |
|---|---|---|---|
| Before measurement Python / Python without torch | N/A | not queried |5920 /6141MiB|
| After import and CPU setup |False|not queried|5920 /6141MiB|
| After availability check |False;availableTrue|not queried|5920 /6141MiB|
| After explicit cuda.init |True|not yet queried|5920 /6141MiB|
| mem_get_info |True|5072 /6140.5MiB|5840 /6141MiB|
| Allocator reads |True|separate prior sample;allocated0,reserved0|5840 /6141MiB|
| Native driver/runtime queries |True|5072 /6140.5MiB each|5840 /6141MiB|
| After worker exit |process gone|not queried|5920 /6141MiB|

First trial is process-cold only; no GPU/OS reset or cache purge was performed.
Trials02/03 use fresh processes under the same campaign conditions. Three process
repetitions do not establish cross-machine or cross-driver reproducibility.

## Environment and external consumers

RTX4050 Laptop,SM89,UUID462b4d1e-8acd-8721-7759-470ae5e4bc33. Driver591.62;
native driver API13010 (=13.1),runtime API13000 (=13.0);torch2.13.0+cu130,
Python3.12.13,WSL2. Driver API capability and runtime build are different versions,
not an observed incompatibility. No dtype,SDPA,FLA or GDN compatibility test ran.
No FLA or Triton import was observed in worker modules.

All external compute-process queries succeeded. Trial01 sometimes lists its own
worker PID39286 with name`[Not Found]` and memory`[N/A]`;other samples and all
trial02/03 process lists are empty despite active CUDA workers. This demonstrates
that empty listings cannot establish absence of GPU consumers. More generally, NVIDIA documents
[limited NVML/process-query support under WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html#features-not-yet-supported).
No foreign process was terminated and no driver setting was changed. The local
video-generator installation was removed before this campaign,as separately
authorized; its absence does not prove it caused the older failure. That software
was not observed running at gate001,and exact old CUDA bytes are irrecoverable.

## What explains the failure, and what remains unknown?

**Established:** the old threshold is not met by the CUDA backend's current
available-memory report. It misses by48MiB,not by gigabytes. PyTorch's tensor/cache
allocator has no recorded occupancy,so those counters do not explain the shortfall.
The same low free value is returned below the Python wrapper by both native CUDA
interfaces. It is therefore not just an incorrect Python subtraction or conversion.

**Unresolved:** whether the768MiB same-stage disagreement reflects context/runtime resources,
WDDM/WSL accounting/reservations,unobserved consumers,or a combination. The first
CUDA free observation occurs after initialization; there is no same-API before-init
baseline. The external80MiB drop/recovery is associated with first mem_get_info
and process lifetime,not the earlier explicit torch init flag. The repeated
association supports a process-initialization/context explanation for that visible
change,but does not isolate its exact native mechanism. **Do not label768MiB
measured initialization overhead**,physical
leak,PyTorch allocator reservation or a proven WSL bug. No native-Linux comparison,
driver intervention or allocation stress test was performed.

### Interpretation correction

The first progress message used the pre-query5920MiB snapshot for an848MiB
difference and implied constant external readings. Full stage pairing and the
independent auditor corrected this to5840MiB/768MiB,with an80MiB external stage
change. The saved raw logs and computed SUMMARY.json were already correct and
have not been modified. The initial all-empty process-list description was also
corrected to the exact trial01 self-PID observation above.

## Budget,errors and tests

Parent campaign wall **16.474064291s <120s**,3/3 workers completed,45 worker events
and102 external events retained. No timer SIGTERM/SIGKILL; unconditional owned-group
cleanup found the group already absent. No diagnostic runtime errors or OOM.
No tensors/models were allocated by the tool;no model kernels,training,JIT,
allocator-cap changes or `empty_cache` calls. The unused budget was not reused.

Pre-run fake tests caught an emitter argument-name collision in test code;fixed
before any CUDA execution. Independent review additionally caught deadline,
orphan-cleanup,raw-retention and UUID issues;fixed prospectively and covered by
regressions. CPU regression120PASS/10excluded39.99s preceded final two logging
hardening changes;final targeted11PASS0.57s covered the finished tool. Exclusions
were five old optimizer/training and five old CUDA tests;no training was run.

## Budget decision and next gate

No evidence requires shrinking A/B model scale or a training budget: neither was
tested. Old gate001 stays **NO-GO**,and its5120MiB threshold is unchanged. Merely
rounding5072 up to 'about5GiB' would conceal a genuine condition failure.

The future intake needs [the observability proposal](CUDA_INTAKE_OBSERVABILITY_PROPOSAL_002.md),
not a retrospective patch. For a **new primitive-only kernel qualification**,we
have enough evidence to design a much smaller workload and explicit budget. It
should evaluate one vetted chunk/recurrent operator against the CPU oracle first,
with its own low allocation cap,headroom and deadline;it is not the full scale-S
model gate. Its minimum-free rule must be justified by that workload and frozen
prospectively,not chosen just to pass5072MiB. No such kernel run is performed here.

Verdicts: **DIAGNOSTIC COMPLETED / READINESS FAILURE REPRODUCED / OBSERVABILITY
GAP CLOSED FOR NEW RUN / ROOT MECHANISM PARTLY UNRESOLVED / GO_DESIGN_ONLY FOR A
NEW SMALL KERNEL GATE**. Optimized GDN remains **NOT TESTED**.

## GPT-6 summary

Source2f537bb,raw7e98c3f. Three fresh workers return exactfree5,318,377,472bytes
(5072MiB),total6,438,780,928bytes;allocated/reserved0. Driver/runtime agree exactly;
NVIDIA reports5840MiBfree at that stage,768MiB higher for the same UUID. Its
free reading drops80MiB at mem_get_info and recovers after exit. Old5120 minimum misses
by48MiB in3/3. Campaign16.474064291s,no model/FLA/Triton/JIT/training/large allocation.
435 historical files unchanged. Native CUDA accounting—not tensor/cache occupancy—
supplies the lower number;its physical/context/WSL cause remains unresolved. Next:
design a separately bounded small kernel gate;do not rerun or relax gate001.
