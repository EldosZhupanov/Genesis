# FOUNDATION CUDA DIAGNOSTIC002 — prospective protocol

Question: at which observable API stage does CUDA readiness diverge from external
NVIDIA reporting, and is PyTorch allocator occupancy sufficient to explain it?
No claim that initialization overhead is already the cause. No model/kernel
qualification or old-gate retry is included. Source/protocol/test and independent
review are committed before the one diagnostic campaign.

## Prior failure and dependency map

Base4cee8e4,branch `research/foundation-cuda-diagnostic-002`. Previous evaluated
workerf93b7ce: torch,F,function and model-module imports (definitions only),signal
handler,CPU threads2,TF32 flags off,config/read-only setup,then guard,CUDA availability,
`torch.device('cuda:0')`,then `torch.cuda.mem_get_info()` at line95. Its line96
asserted free>=5120MiB before persisting exact free/total. No explicit cuda.init;
`mem_get_info` may initialize CUDA lazily. No model object or CUDA tensor existed.

Read-only map: old `tools/foundation_gate_gpu.py` -> foundation modules ->
`src/genesis/__init__.py` -> EXP model declarations; no inference call on import.
Old watchdog -> worker -> run002 metadata/journal/summary. New diagnostic ->
stdlib parent + new child-process stages -> installed torch CUDA API only.
Existing `deadline_alarms` is reused unchanged. Old model and gate source unchanged.

Installed torch source: default is_available calls cudaGetDeviceCount (may invoke
cuInit even while torch.cuda.is_initialized remainsFalse); explicit init calls
_cuda_init. mem_get_info wraps runtime cudaMemGetInfo. allocated counts tensors,
reserved counts PyTorch allocator memory; neither is total device occupancy.
Relevant installed source files/hashes are retained in LOCAL_SOURCE_REVIEW.json.

## Fixed observations and run order

Three **new sequential Python processes**,same executable/environment,threads2,
TF32 off,no tensors. Trial01 is first process-cold invocation in this campaign,
not a guaranteed cold GPU/OS cache. Trial02/03 repeat in new processes after exit.
No reboot,cache purge,driver reset,clock manipulation or process termination.
This diagnostic follows removal of the local ComfyUI/video installation; it is
not an unchanged-environment reproduction of yesterday's missing byte count.
There was no evidence that video software was running during gate001.

Parent uses stdlib only. It samples external nvidia-smi before each *measurement
Python worker* launch,then at every acknowledged stage while the worker is paused,
and after that worker exits. The orchestration Python already exists: 'before
Python' means before the measured child,not before every Python process on host.
Both GPU fields and compute-process query stdout/stderr/status are retained.

Worker stages: Python/no torch; begin/import torch; CPU/TF32 setup; availability;
begin/explicit cuda.init; initialized; begin/mem_get_info; exactCUDAfree/total;
allocator allocated; allocator reserved; observation of unchanged5120MiB threshold;
driver/runtime versions + read-only native memory queries; identity;completion.
CUDA reads and NVML observations are temporally adjacent,not atomic simultaneous.
Worker waits for parent's acknowledgment to prevent crossing stages during SMI.
Analyzer matches the CUDA device UUID to the external GPU UUID; unmatched identity
keeps differences unavailable,never assumes visible CUDA0 means NVIDIA index0.
Native API probes have one combined call window,not individual latency estimates.

Log JSONL with process/source,absolute monotonic_ns,API start/end timestamps,
flush+fsync before notification,exceptions and tracebacks. Exact memory bytes are
durable **before** allocator reads and threshold classification. Low free memory
is an observation,not an exception in this diagnostic,so all3planned trials can
observe it. A runtime error/timeout stops remaining trials and retains partials.
Unavailable prereadiness values are null,not invented zeros.

Native ctypes probes use only already-mapped libcuda/libcudart (RTLD_NOLOAD),after
init. cuDriverGetVersion/cudaRuntimeGetVersion and cuMemGetInfo_v2/cudaMemGetInfo
are read-only probes; their statuses and exact counts are retained. No context
creation via native probes,no allocation or kernel launch. No FLA/Triton import
is requested; record whether torch itself imported either package as a side effect.

## Budget and stop

One campaign with total parent wall cap120s,including3children,imports,all external
sampling and startup. Independent process-group SIGTERM at115s and SIGKILL at119s
reserve cleanup before120s. Each worker deadline30s; each SMI call timeout<=3s
bounded by remaining cooperative time. Only our process group may be signalled. Leader exit is followed by unconditional
cleanup of that owned process group before timer cancellation,so surviving workers
cannot suppress SIGKILL by outliving the leader. External sampling also uses the
remaining per-worker deadline; parse/timeout errors retain raw stdout/stderr/status.
No retries,no installations,no CUDA allocator setting changes,no empty_cache,
large VRAM allocation,models,training,JIT or automatic gate001 execution.
CPU unit/regression checks occur before the campaign with CUDA hidden and no
optimizer tests. Analysis afterwards is stdlib read-only,not another GPU attempt.

## Analysis and decisions fixed before observations

Keep every trial/error. Report exact CUDA free/total,allocated,reserved by stage,
external SMI free/used/total and conversions from integerMiB(resolution1MiB).
Compute same-stage external-free minus CUDA-free bytes,with timestamps/source.
Verify GPU identity and per-process stage order. No statistical speed inference.
Threshold5120MiB=5,368,709,120bytes is unchanged; equality passes the old criterion.
0/3 failures means not reproduced now;3/3 means reproduced in this environment;
other counts mean variable readiness. No estimate of yesterday's missing bytes.

If allocated/reserved=0 while exactCUDAfree is low,the PyTorch tensor/cache
allocator is not the observed occupant. Init stage association alone does not
prove physical allocations or a WSL accounting cause. Driver/runtime agreement
narrows wrapper-versus-backend explanations; NVML discrepancy does not uniquely
identify driver policy,initialization reservation or other Windows GPU activity.
An empty WSL compute-process list does not prove absence of other consumers.

Memory-budget recommendation must follow observations,not redefine the old gate.
No model-fit,OOM,energy,architecture quality or optimized GDN compatibility claim.
A fresh kernel gate may be proposed only with explicit unresolved readiness
conditions and a new bounded freeze; it is not authorized/run by this diagnostic.

Primary references: [NVIDIA WSL limitations](https://docs.nvidia.com/cuda/wsl-user-guide/index.html#features-not-yet-supported),
[PyTorch CUDA memory management](https://docs.pytorch.org/docs/2.13/notes/cuda.html#cuda-memory-management).
Installed source is authoritative for local call order; live docs are contextual
and can differ from installed version. No hardware-reset/native-Linux comparison
is available to establish WSL causality.
