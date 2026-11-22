# FOUNDATION-FP32-BACKWARD-002 — CUDA-first prospective protocol

2026-11-22. Base0dace35. New ID/claim/privatecache; old A002 and FP32-001 frozen.
One user-authorized campaign only after independent exact-source PASS_PRE_RUN.
No BF16, neuraltraining, optimizer, model A/B, Gate004, cloud or push.

## Question and unchanged numerical contract

Can official pinned FLA0.6.0 generic Triton GDN compute correct FP32 chunk gradients
on RTX4050SM89? Previous FP32forward evidence remains INHERITED_VALIDATED_A002.
No repeat of full forward sweep. Numerical worker is the immutable implementation
`tools/foundation_fp32_backward001.py::worker`, invoked with new runtime path/
settings bindings only; its source file is not edited. New nativeintake wrapper
adds observability and rejection before FLAimport, without changing recurrence.

Exact fixtures fp32_T64_unit_nonzero / fp32_T64_negative_nonzero:
B1,T64,H2,K32,V32,chunk64,nonzeroh0. q/k normalized before fixture freeze,
externalbeta(0.1,0.9)/(0.1,1.9), alpha=exp(log_alpha),g∈[-.05,-.001].
Statekey-by-value[B,H,K,V];D=alpha*M;M=D+beta*k*(v-kᵀD)ᵀ;o=qᵀM.
FLA flags scale1,output_final_state=True,state_v_first=False,
use_qk_l2norm_in_kernel=False,use_beta_sigmoid_in_kernel=False,
allow_neg_eigval=False because externalbeta is already parameterized.
Loss mean(o.float()²)+mean(final_state²), including state cotangent.

Six gradients q,k,v,log_alpha,beta,initial_state,2backwards/case. Both independent
FP64scan and triangularsolver must agree beforeGPU and be independently recomputed
from original FP32inputs in post-run CPUaudit. Both GPUrepeats must individually
pass both oracles, all gradients finite with positive tensorL2norm (not every
entrynonzero). Compare repeats by same unchanged tolerance; record bitwiseequality
separately. Pointwisegradient atol2e-6,rtol.02 AND relativeL2<=.02.
Output/state original FP32chunk atol5e-4,rtol.003. No tolerance tuning/clipping.
All witnesses and exact memory snapshots saved before assertions. First real
intake/CUDA/JIT/numerical/OOM/deadline failure stops compute, never retried.

## CUDA-first worker and native intake

Parent is stdlib-only; no Torch import/threadpool beforefork. First owned command
is the CUDAworker. There are no external NVIDIA commands before or during it.
Inside worker: explicit CUDAinit, torch.cuda.mem_get_info exactfree/totalbytes,
allocated/reserved/lifetimepeaks separately; torch CUDAdevice properties for
UUID/name/compute capability; native cuDriverGetVersion/cuMemGetInfo_v2 and
cudaRuntimeGetVersion/cudaMemGetInfo via already mapped CUDA libraries.

Emit all native returncodes/values/UUID/SM89/name before assertions. Reject wrong
UUID462b4d1e-8acd-8721-7759-470ae5e4bc33, wrongSM89/name, native APIerrors,
nonpositive/incompatibledriver/runtimeversions, totaldisagreement or lowfree.
No NVIDIAtelemetry result substitutes for CUDAintake success. Emit verifiedintake
before FLAimport. Missing intake verification never becomes PASS by assumption.

FLA0.6.0 rev413ad2c655ece57b94bc9ddc51fdbd43cf09d984, Torch2.13.0+cu130,
Triton3.7.1/NumPy2.5.4/einops0.8.2, same pinned wheelhashes and405/31RECORD checks.
CONFIG retains every001 numerical/resource/backend setting exactly, except ID.

## Resources/cache/timing

AdditionalTorchallocated<=512MiB; observedCUDAfree>=1024MiB; wholecampaign<=300s.
T64staticallocatedestimate403850240B=385.1416015625MiB includes256MiBautotuner
L2flush+128MiBreserve+live/workspace/adjoints. Initialheadroom requirement1GiB+
512MiB+128MiBdriverallowance. Reserved allocatorguard512MiB is separate from
allocated. Never reset peaks betweenstages. Final snapshot required for MEMORYPASS;
peak covers the full executed CUDA path, but sampleddevicefree is not a guarantee
of continuous free memory under arbitrary externalworkloads.

Reviewed A002cache462files/56completegroups/456eligible copied into a fresh002
privatecache. Relocate392absolutegroupchildpaths, exclude originalcudahelper.so
and5unfinishedIR/PTX/source. Original001privatecache and originalA002cache remain
unchanged. Verify old/source/version/dtype/SM89 and privatefilehashes before run.
Inherited compiler wrapper verifies returnedCUBIN hash and logs namedcompiler
call duration plus INHERITED_DISK_HIT/COLD_MISS/NEW_THIS_CAMPAIGN_REUSE.
In-memory JIT hits need no compiler.compile call. These are not pure kernel times.
Estimated13–14remainingFP32candidates~130–170s planning scenario, not a guarantee.

After both cases/repeats correctnessPASS: memory completion then2warmup/5samples
chunkforward/backward percase. Store all synchronizedwall/CUDAevent intervals.
Backward timing excludes its forward/loss construction; CUDAevent interval may
include launch/hostidle, not isolatedkernelduration. Reject new specialization
in measured samples. No fullmodel/architecture/energy superiority claims.

## Absolute supervision and isolated telemetry

Reuse bounded owned-group settlement from001: only ownPGID/leader signalled,
leader remains pinned WNOWAIT until no live(non-Z/X) members, then atomicreap and
ownershipretirement. Foreignprocesses untouched. CPUmocks cover lateexit,
readablestdout,delayedparentobservation,timeout andfirsterrorpriority.

Workdeadline280s,cooperative270s,cleanup288s,finaltelemetry<=298s,terminal299.95s
within300s. Creation/commands/cleanup/summary writes andstdout remain bounded.
One exclusive durable newclaim; no resume, retry or spending leftoverseconds.

Only AFTER worker termination/ownedcleanup, at most2externalNVIDIAqueries,
3s/query includingcleanup. No periodic SMI inside timing. Each telemetry command
has a local error/trace/stdout/stderr record. Ordinarytimeout/nonzeroexit while
before the absolute finaldeadline is isolated and cannot set scientificfirsterror
or change proven numericPASS. Telemetrycleanupfailure, remainingownedprocess or
absolutecampaigndeadline remains a primary supervisionerror and can prevent
aggregate FP32GO; it never rewrites proven gradientPASS to FAIL.

Post-worker snapshots cannot establish clocks/thermals DURING timed operations.
TELEMETRY_COMPLETENESS=PARTIAL if any valid postdata exists, UNAVAILABLE otherwise;
even both queriesPASS are not FULL performance metadata. Errors are retained and
reported, not silently discarded. Missingtelemetry alone neverchanges kernelPASS.

## Reporting/gates

CUDA_INTAKE derives from logged verifiednativeintake/error, not sourceapproval.
FP32_BACKWARD/GRADIENTS/MEMORY/STEADY_TIMING follow completed proofs only.
CACHE_REUSE PASS requires actual validated inheriteddiskhit; absence remains
NOT_TESTED. Final FP32GO requires both cases*2repeats*6gradients, memoryfinal,
all4timingcells, parentexit0/emptyhardmarker/ownedcleanup and independentrawaudit.
OVERALL_PRIMITIVE_GATE staysPARTIAL; BF16NOT_TESTED regardlessFP32success.
No BF16/Gate004/fullmodels without separate authorization.
