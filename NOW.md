# Current state — 2026-11-19

FOUNDATION-KERNEL-003 STOPPED_AT_STATIC_PREFLIGHT / CONSTRAINT_BLOCKED.
Read research/FOUNDATION_KERNEL_GATE_003.md,
research/FOUNDATION_KERNEL_NEXT_STEPS.md and
results/foundation_kernel_003/design001/{SUMMARY,metadata,verification}.json.

Branch research/foundation-kernel-gate-003 from134e74e; prospective frozen source
765b8e7; static evidence/incident a88ab17. Independent final review PASS for static
stop only (not runtime certification),43frozen sourcehashes verified.
No GPU campaign, optimized FLA import/kernel/JIT or push. The installed
Triton3.7.1 default autotuner allocates256MiB L2-flush buffer with live inputs.
Thus proposed256MiB additional allocated cap cannot pass; no observed OOM/SM89
incompatibility. Proposed512MiB new cap, retain1GiB free and300s, NOT activated.
Maximum analytical estimate388.51953125MiB includes128MiB unmeasured allowance.

Official fla-core0.6.0/einops0.8.2 bytes/SHA/RECORDs verified; five files match
Git413ad2c655ece57b94bc9ddc51fdbd43cf09d984. CPU32cases/24gradients audited;
471preexistingtrackedhashes intact. Final CPU130PASS10optimizer/CUDAexcluded64.19s.
Incident: initial filter ran legacy two CPU AdamWsteps,0.142310526s job; preserved
INCIDENT_001/result/checkpointhash. No historical checkpoint change. Legacy pytest
collection queried CUDA availability; no GPU computation. Do not claim no optimizer
execution at all. All optimized recurrent/chunk/grad/BF16 measurementsNOT_TESTED.

Next: accept and prospectively freeze amended memory contract, independently review
currently unexecuted/guarded harness, then ONE bounded generic FLA campaign.
No Gate004/model run, training, architecture expansion or automatic retry.
A remains baseline,B candidate,C deferred; strategic direction unchanged.
