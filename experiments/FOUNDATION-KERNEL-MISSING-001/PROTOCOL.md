# FOUNDATION-KERNEL-MISSING-001 — frozen design and resource stop

2026-11-22. Parent: A002, source147f91f. This is a new experiment ID.
**GO_DESIGN_ONLY. GPU execution is not approved by independent resource review.**
The user's conditional authorization requires PASS_PRE_RUN; that condition is
not met. This record does not consume a new GPU campaign or create a claim.

## Question and inherited evidence

Can pinned FLA0.6.0 generic Triton kernels provide correct chunk gradients,
BF16 forward/backward and bounded memory/steady latency on RTX4050/SM89?
A002's FP32 recurrent/chunk16-case matrices remain inherited validated evidence,
not a new forward run. No architecture/model-quality or novelty claim is tested.

Canonical recurrence: D=exp(log_alpha)M; M=D+beta k(v-kᵀD)ᵀ; o=qᵀM,
state layout[B,H,K,V]. Reuse unchanged official kernels, scale1, normalized
fixture keys, external beta, state_v_first=False, output_final_state=True,
internal qk normalization/sigmoid disabled; allow_neg_eigval=False because beta
is already supplied externally in its registered range. No dependencies changed.

## Minimal full-closure proposal, not runnable

B1,T64,H2,K32,V32,chunk64,nonzero initial state. Two beta regimes per dtype:
unit(0.1,0.9),negative-eigenvalue fixture(0.1,1.9); alpha=exp(g),g∈[-.05,-.001].
Use four original frozen fixtures listed in CONFIG. No new seed or training.

Order if a future independent resource review approves a successor:

1. FP32 chunk forward required to construct autograd graph, then six gradients
   q,k,v,log_alpha,beta,initial_state, both regimes.
2. BF16 chunk forward/backward both regimes; BF16 recurrent forward once each.
3. Complete memory qualification, including final snapshot and allocator lifetime
   peaks. Only after correctness: warm timing2warmups/5synchronized repetitions
   on completed variants (chunk/recurrent forward, chunk backward), no sweep.

The objective is unchanged: mean(o.float()²)+mean(final_state²). FP64 scan and
independent triangular oracle must agree for outputs/state and all six gradients.
FP32 and BF16 gradient comparisons retain separate pointwise tolerances AND
relative-L2 limits. CONFIG copies the original tolerances exactly; no retuning.
BF16 CPU reference starts from exactly BF16-quantized q,k,v and FP32g,beta,h0.
CPU oracle agreement does not establish GPU gradients or BF16 correctness.

## Original prospective resource contract

512MiB additional PyTorch allocated, ≥1024MiB remaining CUDAfree, whole campaign
≤300s, external query≤3s. No automatic retry, training, optimizer or Gate004.
A future launcher must include process creation, observations and cleanup in an
absolute deadline, keep logs before assertions, preserve the first failure and
kill only owned processes. Reuse of reviewed A002 supervisor requires new tests
and an exact-source PASS_PRE_RUN; no launcher is supplied in this design-only task.

T64 static allocated bound403850240B(FP32)/403817472B(BF16), each includes
256MiB autotuner L2 flush+128MiB reserve+live tensors/adjoints/workspaces.
Maximum385.1416015625MiB, leaving126.8583984375MiB beneath512MiB.
These are modelled bounds, not observed peaks. Allocated, reserved and device free
are distinct. Additional128MiB untracked-driver headroom remains in intake logic;
that headroom is not claimed to cap all driver memory. Runtime monitoring/final
snapshots and allocator guard would still be required. Memory is not the current
blocking estimate; JIT wall time is.

## Cache provenance and reuse policy

CACHE_REVIEW hashes all462files/82504202bytes without importing/executing them.
56complete metadata+CUBIN groups targetcuda/arch89/warp32,Triton3.7.1.
56groups have392valid child paths and ELF/PTX SM89 structural checks.
8completed autotune records are potential performance hints, not correctness.
Eligible456files;6excluded files include unfinished5-file dqkwg IR/PTX and the
cuda_utils.so helper. These counts are checked by the
CPU inspector. Source-only RVTMVKM... is never reusable executable evidence.

No BF16 CUBINs exist; original typed IR and autotune dtype keys are FP32.
FP32 backward is only partially cached (dv_local9,dhu4,dqkwg2); no dqkwg winner,
prepare_wy_repr_bwd absent. Same source/version/SM/compile-options are necessary
for reuse; actual Triton hash resolution must determine runtime hits.

Do not write into A002 cache. A future campaign should copy only complete groups
and reviewed autotune records to a distinct cache, translate absolute child_paths
inside copied __grp__ JSON, verify bytes before/after, exclude incomplete artifacts
and rebuild helpers rather than treating old .so as reviewed kernel code.
No cache has been copied, seeded, modified or executed here. Runtime hit/miss,
warm latency and BF16 cold compilation are NOT_TESTED.

## Cost model and stop decision

COST_ESTIMATE distinguishes243.619205198s directly logged compiler wall(56calls)
from family attribution inferred by matching56CUBIN mtimes with56completion events.
That attribution is not a named-kernel instrumentation measurement.

Static specialization scenario:7pendingdqkwg+6uncachedWYbackward+possibly1reverse
cumsum+23BF16forward+35BF16backward+1BF16recurrent≈73new binaries. Autotuner
resource pruning can change counts; they are neither measured misses nor a bound.

Scenarios including20s assumed overhead:239s at3s/binary;337.575s using the old
4.350s global mean;391.294s weighting known slow dqkwg. These are assumptions,
not confidence intervals. They omit any guarantee about CPU load, filesystem,
autotuning, NVIDIA queries or dtype-specific compilation. A002 cannot justify
claiming the optimistic scenario as expected time. Independent review finds the
full closure proposal lacks a realistic safety margin in300s: **do not execute**.

## Smaller successor proposal and acceptance

Recommend a separately approved FP32-only campaign: same T64/two regimes,
chunk six gradients, memory finalization and warm chunk-forward/backward timing.
Expected missing candidates roughly13–14, scenario~130–170s including overhead;
uncertainty remains and a new exact-source review is mandatory. BF16 stays a
separate unresolved stage; an FP32-only PASS cannot become full primitiveGO.
Alternatively a larger whole-campaign limit needs a newly justified contract and
explicit user approval; no higher limit is adopted here.

This design closes successfully with reproducible cache/dependency/CPU-oracle
checks and the resource rejection. GPU fields remain NOT_TESTED. The cumulative
primitive gate remains PARTIAL; full A/B GPU models remain NO-GO pending missing
primitive correctness and memory/timing qualifications.
