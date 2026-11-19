# FOUNDATION-KERNEL-003 — prospective amendment A001

2026-11-19. User explicitly accepted: additional PyTorch allocated<=512MiB,
remaining CUDA free>=1024MiB, whole GPU campaign<=300s, one campaign only,
no training/optimizer/retry/budget extension. This acceptance replaces no historical
threshold: original Gate001, Gate003 protocol/config/design001 stay byte-identical.

This record governs only this primitive campaign. Old protocol's mathematical
matrix, shapes, dtypes, tolerances and sources are incorporated by reference
../../PROTOCOL.md and ../../CONFIG.json, with the explicit changes below. It does
not authorize modelGate004, package upgrades or alternative kernels.

## Memory calculation and controls

CONFIG.json enumerates per-T/dtype payloads and source-based allowance:
live q/k/v/g/beta/h0/output +40 FP32 vector work/adjoint buffers +12 FP32
triangular buffers +8 chunk-state buffers +**256MiB mandatory Triton L2 flush**
+**128MiB declared unmeasured reserve**. Maximum407392256bytes=388.51953125MiB,
under536870912bytes=512MiB by123.48046875MiB. The allowance is not a peak guarantee.
No artificial512MiB stress allocation. Compiler host RAM is not GPU allocation.

Measure baseline allocated immediately after initialization. Lifetime additional
peak=peak_allocated-baseline, no resetting after input/autotuner allocation.
Persist exact cuda.mem_get_info free/total bytes FIRST, then allocated/reserved/
both peaks, then threshold assertions; preserve earlier bytes if counters fail.
PyTorch mem_get_info is a CUDA Runtime memory query; also record native
cudaMemGetInfo/cuMemGetInfo/version observations at intake and successful end.
Reserved differs from allocated. A per-process allocator fraction imposes an
additional conservative **reserved-memory** limit baseline+512MiB; this does not
bound driver/module allocations outside PyTorch. Track their observed impact via
free-device bytes, independently of allocator counters. Intake additionally
requires1GiB+512MiB+128MiB free as a conservative headroom check. Observe every
recorded operator boundary/gradient phase and finalization. Continuous free memory
between samples cannot be certified; concurrent external allocation remains a risk.

## Sources and correctness

Use the same audited MIT fla-core0.6.0 wheel/Git413ad2c655ece57b94bc9ddc51fdbd43cf09d984
and einops0.8.2; recheck all wheel/RECORD/extracted bytes and versions before run
and import. Torch2.13.0+cu130, Triton3.7.1, no updates. Generic Triton only;
dispatch/TileLang/Gluon/TMA/fast-ops disabled, fresh cache, standard autotuner
unchanged including its L2 buffer. Vendor autotuner config exploration is part
of the specified operator; the harness never retries a failed public invocation.

Reuse immutable32 CPU fixtures (FP64 scan and independent triangular solve),
never regenerate them in place. B1/H2/KV32,T16/64/128/256,zero/nonzero states,
beta(0,1)/(0,2). qkv FP32 orBF16,g/beta/h0 FP32; log(alpha),scale1,K-by-V.
Exact CPU-reference orientation and output/final-state formulas are unchanged.
Both the output and state loss are differentiated for all6 inputs on T64/nonzero
for both regimes/dtypes. No recurrent backward (official inference-only path).

In addition to inherited elementwise tolerances, require relative gradientL2
error<=0.02 FP32/0.08 BF16 to reject zero-gradient false positives. These thresholds
are prospective, added before any GPU results. Compare exact shape before numeric
tests, require output dtype=inputq dtype and final stateFP32. No broadcasting PASS.
Save each operator's output/state witness under a unique name **before checks**.
Split continuation for everycase; token continuation/causality/repeat/state-off at
T16. Compare token final state too. Chunk/recurrent output AND state against each
other and CPU. BF16 reference uses the same quantized input, not the unrounded one.

Order: CUDA allocation→native causal SDPA smoke→FP32 recurrent→FP32 chunk→
reference/continuation checks as each invocation completes→FP32 gradients→BF16
matrix/gradients→bounded timing. Earlier comparisons fail immediately rather than
deferring known errors until after more kernels. Main statuses identify reached
FP32 qualification; completed_matrices and BF16 status explicitly disclose dtype
coverage. An error in a later dtype does not erase earlier completed evidence.
GO requires all32 cases/operator,4 gradient cases and timing matrix; no CPU PASS
can substitute for a missing GPU stage.

## Harness qualification and errors

Canonical active entrypoint: tools/foundation_kernel003_a001.py; historical
guarded prototype remains frozen and is not used to execute. CPU tests cover exact
byte journaling before counter failure, boundary memory decisions, shape and zero
gradient counterexamples, failure-priority reconciliation, and real CPU process
watchdog kill. Import/help and direct unowned-worker refusal require no GPU.
Run only explicitly named CPU test files; never collect old GPU/optimizer tests.

Independent read-only review must PASS_PRE_RUN, identify exact source/config
hashes and be committed before execution. Launcher checks those hashes and clean
Git. A persistent exclusive CAMPAIGN_CLAIM.json prevents an automatic retry into
another directory. GPU worker must be spawned in the parent's owned process group.

Start whole-campaign clock before external GPU observations/worker creation.
Worker cooperative270s; independent parentSIGTERM280s/SIGKILL288s leaves cleanup
and observation room under300s. Absolute timers address PGID even if leader exits;
cleanup own group before cancelling timers. External queries have<=1s timeouts
and absolute299s observation cutoff. Write watch/summary even on query failure.
Parent exit follows reconciled finalstatus, not merely worker exit0.
First observed public-call failure stops immediately, retains durable journal,
stderr/traceback/inputs/witnesses; no resume/retry. First real numerical/runtime
NO-GO cannot be downgraded toPARTIAL by a later final-observation timeout.

PARTIAL covers time interruption/missing final observations; NO-GO covers observed
numerical/kernel/import/memory error. Memory measurement unavailable is NOT_TESTED,
not inferred OOM. Never infer a kernel result from CPU-only tests. Finite/shape/
causality/repeat criteria remain binding; no threshold tuning after execution.

## Timing and evidence

Install observational compiler.compile wrapper **before FLA import/JIT binders**.
Record compiler invocation wall separately from cold operator invocation (which
also contains autotuning/launch/synchronization). No claim that cold minus warm
equals pure compilation. Steady host-delivered synchronized forward/prefill/step,
backward excluding forward and loss construction, and state D2H:two warmups,five
repeats per dtype/T. GPU timings exclude witness serialization/CPU comparisons;
do not compare this operator to a wholeTransformer. External NVIDIA clocks,
temperature,power,memory every~5s; no energy-efficiency claim.

Raw result path results/foundation_kernel_003/A001/run001, immutable metadata,
journals,witnesses,compiler events/watch/summary; no modification to design001.
Independent CPU review recomputes witness errors and checks protection/source
hashes. A GPU rerun is NOT part of audit; would need new authorization.

Replay after the one authorized campaign is documentation only, not automatic
permission. CPU-only: `.venv/bin/python tools/foundation_kernel003_a001.py preflight`.
Authorized launcher after freeze/review:
`.venv/bin/python tools/foundation_kernel003_a001.py run --output results/foundation_kernel_003/A001/run001`.
