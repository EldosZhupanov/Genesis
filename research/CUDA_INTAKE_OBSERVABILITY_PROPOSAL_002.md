# CUDA intake observability — proposal002

Status: proposal only; old gate/model implementation and5120MiB threshold are
unchanged. This is not permission to repeat gate001 or lower its requirement.

For a future qualified launcher:

1. Preserve parent NVIDIA snapshots and explicit measured-worker process identity,
   timestamps,CUDA visibility/allocator/module-loading environment and source SHA.
   Match GPU UUIDs; NVML index0 and visible CUDA0 are not necessarily the same GPU.
2. Log before/after import,availability and explicit CUDA initialization separately.
   `cuda.is_available()` can initialize the driver without marking torch initialized.
   Record exact call windows,not only stages separated by subprocess waits.
3. Write and flush exact `mem_get_info` free/total bytes immediately after the call,
   before reading other counters or evaluating limits. Persist measurement source,
   device,identity and interval; preserve errors/partial raw stdout on parser failure.
4. Log allocator allocated/reserved and configured capacity separately. Those
   counters do not account for every driver/context allocation or other process.
   Do not call free device bytes 'free allocator capacity'.
5. Write the decision **after** its supporting observation. Return explicit states:
   - `CUDA_UNAVAILABLE` or `CUDA_QUERY_ERROR`: no valid free-memory observation;
   - `INSUFFICIENT_FREE_MEMORY`: passive free-byte check below frozen intake minimum;
   - `PROCESS_LIMIT_EXCEEDED`: an explicit declared process-cap check failed;
   - `ALLOCATION_OOM`: a real allocation attempt reported OOM; retain original
     exception,requested allocation,allocator counters,cap and device readings.
     The exception alone does not identify global exhaustion,fragmentation or a
     process/driver budget; keep cause `UNRESOLVED` until supporting evidence exists;
   - `READY_FOR_NEXT_TEST`: intake only,not a kernel or model correctness PASS.
6. Avoid broad `REFERENCE_ONLY` classification for failures before backend tests.
   Report `BACKEND_NOT_TESTED` independently of a CPU-reference qualification.
7. Use one frozen run ID/command per campaign,no output overwrite,and group cleanup
   that still kills owned descendants after the leader exits. Never kill unrelated
   consumers or rely on an empty WSL NVIDIA process listing as isolation proof.

Any revised minimum free memory needs a new versioned budget contract justified by
observed initialization/backend overhead and workload/scratch/allocator estimates.
An initialization-only diagnostic cannot establish model peak memory or a safe
training budget. Reference old5120MiB requirement and retain its failure unchanged.
No patch to `tools/foundation_gate_gpu.py` is applied in diagnostic002.
