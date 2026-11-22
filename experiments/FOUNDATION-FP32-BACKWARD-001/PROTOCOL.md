# FOUNDATION-FP32-BACKWARD-001 — prospective protocol

2026-11-22. Base bfb6280; separate branch research/foundation-fp32-backward-001.
User explicitly authorizes one <=300s campaign only after source-bound independent
PASS_PRE_RUN. Never reuse A002 claim, cache output directory or frozen result.
No training, optimizer steps, BF16, model A/B, Gate004, seeds or cloud/push.

## Scope and inputs

Question: does official pinned FLA generic Triton chunk GDN compute correct FP32
backward on RTX4050/SM89? FP32_FORWARD=INHERITED_VALIDATED_A002; necessary forward
for autograd is not a repeat of the original full sweep.
B1,T64,H2,K32,V32,chunk64,nonzero h0, two original fixtures:
fp32_T64_unit_nonzero and fp32_T64_negative_nonzero. q/k normalized; beta is
supplied externally in(0.1,0.9) or(0.1,1.9), alpha=exp(log_alpha), g∈[-.05,-.001].
Formula/layout/flags exactly as A002: key-by-valueM[B,H,K,V],
D=alpha*M; M=D+beta*k*(v-kᵀD)ᵀ; o=qᵀM; scale1; output_final_state=True;
state_v_first=False; internalnorm/sigmoid=False; allow_neg_eigval=False because
external beta is already parameterized. No math or kernel edits.

Official fla-core0.6.0 revision413ad2c655ece57b94bc9ddc51fdbd43cf09d984,
wheelSHA256b0708b70e0b119cd58a0a5146ea56cb175cef6ed969d8ac60267e3e077ce3ebd.
Torch2.13.0+cu130/Triton3.7.1/NumPy2.5.4/einops0.8.2 and original environment
flags are fixed in CONFIG. Both extracted dependencies are verified against
405/31 wheel RECORD entries before third-party import. No installation/update.

## Correctness criteria, unchanged tolerances

Loss=mean(o.float()²)+mean(final_state²), including nonzero state cotangent.
All six gradients q,k,v,log_alpha,beta,initial_state required; no allow_unused.
FP64 sequential scan and independent triangular solver must agree before GPU;
CPU_ORACLES stores both derived from exact FP32 fixture inputs. After GPU, a CPU
only auditor independently recomputes both again from the frozen original inputs.

For each of2cases run2backwards. Save forward/state and gradients, then exact
CUDA bytes/allocator peaks before assertions. Compare output/state with both
oracles using original FP32chunk atol5e-4,rtol.003. Every gradient tensor must
be finite and have positive L2 norm (not every element must be nonzero).
Compare all six tensors to both oracles: pointwise abs(error)<=2e-6+.02*abs(ref)
AND relativeL2<=.02. No clipping or tolerance changes. Both repeats independently
pass both oracles; pairwise gradient repeat difference passes same unchanged
criterion. Also report bitwise equality separately, without promising bitwise
across different devices/software. Stop on the first blocking error.

## Cache provenance

Read-only missing001 inventory462files/56completegroups/8autotuneJSON was
independently validated; source/versions/dtype/target match A002. Check all original
hashes. Use456eligible files only, exclude cuda_utils.so and incomplete5-file
IR/PTX group. Complete group's metadata target mustcuda/arch89/warp32,Triton3.7.1;
PTX/ELF structural checks and IR source provenance retained. Original cold A002
only executed FP32, so no BF16 binary is claimed available.

Create a fresh private cache without overwriting anything. Copy reviewed complete
files; translate ONLY __grp__ absolute child_paths to private paths. CACHE_SEED
records hashes after relocation. Original cache is verified before/after and
never modified. New missing candidates compile normally under pinned Triton.
Compiler wrapper records begin/return/error, kernel name, hash, CUBIN hash,
seconds, INHERITED_DISK_HIT / COLD_MISS / NEW_THIS_CAMPAIGN_REUSE. In-memory JIT
hits do not invoke compiler.compile; do not equate invocation count to cold count.
Verify inherited returned CUBIN bytes against seed hash. Cold costs include JIT
and autotuning; the first backward wall is not steady-state GPU speed.

## Resources and deadlines

Maximum additional PyTorch allocated512MiB, minimum CUDAfree1024MiB, whole
campaign300s. Estimated T64allocatedbound403850240B=385.1416015625MiB includes
256MiB autotuner L2flush+128MiB reserve+live/workspace/adjoint estimate1114112B+
payload82944B. Spare126.8583984375MiB. This is an estimate, not measured memory.
Use conservative allocator-reserved guard512MiB, without confusing reserved
with allocated. Log exact cudaMemGetInfo free/total and allocated/reserved/lifetime
peaks before every threshold. Require initial free >=1GiB+512MiB+128MiB driver
headroom. Driver memory is not capped by the Torch allocator. Never reset peaks
between stages. Final snapshot follows all timings and native queries; no kernels
follow it. Missing final snapshot => MEMORY PARTIAL, not PASS.

Cost scenario:7remainingdqkwg*12.024s+6newWY*4.350s+possible1reversecumsum*4.350s
+20sassumed overhead≈134.6s; broad130–170s planning scenario, not guaranteed timing.
Unlike full missing001, no59newBF16 variants are added. Actual cachemisses and
resource pruning may differ. <=300s remains a hard bound, no automatic extension.

Supervisor uses reviewed A002 absolute timer, with new bounded descendant wait.
Starts before initial NVIDIA observations/process creation; cooperative270s,
work280s,cleanup288s, final observations<=298s, terminal299.95s. Each SMI query
3s total including own cleanup;100ms reserved for query cleanup. Final metadata,
summary writes and stdout remain under terminal timer. Clean Git, exact-source
review and persistent exclusive claim required before one worker.

Cleanup: signal only owned process group and leader. Keep owned leader pinned
via waitid(WNOWAIT), observe /proc state of same PGID until no non-Z/X members,
then atomically waitpid+retire ownership while SIGALRM blocked. Group zombie
children are terminated but reaped by their actual parent/subreaper, not claimed
reaped by us. Never signal arbitrary discovered PIDs. This contract assumes vetted
worker/compiler children do not deliberately escape their session. Bounded wait
failure is saved and blocks success; first error wins. No PyTorch import/CPU thread
pool in the supervisor: CPU preflight runs separately; parent rechecks stdlib
versions/dependency bytes/frozen hashes before fork.

## Measurements, statuses and analysis

Only after both cases/repeats correctness PASS, record memory completion, then
2warmup+5repetitions for chunkforward/backward per case. Retain all samples.
CUDA events measure stream operator interval including launch/host idle gaps,
not isolated device kernel duration; synchronized host wall is reported separately.
Backward timing excludes its forward/loss construction. No newly seen compiled
specialization during measured repetitions. Record native CUDA APIs and GPU UUID,
thermal/clocks/power snapshots when NVIDIA provides them; no energy-efficiency
claim or comparison with full Transformer.

FP32_BACKWARD/GRADIENTS PASS only if all24 gradient tensors(2cases*2repeats*6)
pass both CPU oracles, norm/finite and repeat checks. MEMORY PASS only with final
snapshot and no observed allocated/free cap violation, with final lifetime Torch
peak; continuous external memory isolation is not claimed. STEADY_TIMING PASS
only if all4operation/case cells have2warmups and5completed samples.
FP32_GATE GO requires all these plus successful parent exit/empty hard marker,
owned cleanup and independent raw audit. OVERALL_PRIMITIVE_GATE alwaysPARTIAL,
BF16NOT_TESTED. Missing summary cannot become PASS by assumption.

Failure outcomes distinguish external query/intake/JIT/SM mismatch/numerical/OOM/
deadline. Preserve stdout/stderr, traceback, witnesses and all negative results.
No retry. If FP32 passes, prepare BF16 gate proposal only; no BF16/whole-model run.
