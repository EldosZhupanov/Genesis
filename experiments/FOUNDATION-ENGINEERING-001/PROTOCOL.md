# FOUNDATION ENGINEERING GATE001 — prospective protocol

Status: pre-GPU specification; final source/config commit is retained in run
metadata before any FLA import or GPU test. Local freeze, not external registration.
Root base6b41653; separate branch research/foundation-engineering-gate-001.

## Object and implementation

A-S: d512,L12,H8,Hkv2,h64,FFN1536,V32768,69,744,640 parameters.
B-S: identical d/L/V,3GDN:1GQA,FFN1152,68,693,584 parameters. No MoE.
RMSNorm/key epsilon1e-6;RoPE theta10000; no dropout; untied embeddings.
GDN beta2sigmoid, logalpha=−exp(A_log)*softplus(a+dt_bias), initialA_log=ln(.1),
dt_bias=−3, output SiLU gate; canonical state[B,H,K,V]FP32. This is the declared
negative-eigenvalue GDN variant, not the original beta<1 restriction. Own code
is an integration of known components, not an exact OLMo checkpoint replica.

Official FLA chunk/recurrent operators use scale1, external key normalization,
precomputed beta, no second beta sigmoid and no automatic backend substitution.
FLA_STATE_V_FIRST=False. Fused recurrent is inference-only. Torch reference scan
and independent triangular solve are oracles, not performance competitors.

## Numerical gates fixed before GPU access

CPU tests: double scan vs independent triangular solve output/state and gradient
atol1e-9/rtol1e-7; gradcheckeps1e-6,atol1e-5/rtol1e-3. CPU full/chunk/token model
atol1e-5/rtol1e-4. Single selected model parameter finite differenceeps1e-3,
absolute1e-5+relative1e-2 against autodiff; not a full-network numerical Jacobian.

GPU error metric NRMSE=sqrt(mean((actual−reference)^2))/max(rms(reference),1e-6),
with independent maximum absolute error. Both limits must pass; all values finite.

| Comparison | Max NRMSE | Max absolute error |
|---|---:|---:|
| FLA BF16 chunk/recurrent vs FP32 scan, same quantized inputs, outputs/state |.025|.10|
| FLA chunk gradients vs FP32 scan gradients, same quantized leaves |.05|.15|
| A/B BF16 full vs token/chunk, logits and recurrent state |.04|.15|
| BF16 model logits vs FP32 model with same BF16-rounded weights |.05|.20|
| GPU same-mode repeated inference |0|0|

Pure-zero reference is judged by maxabs<=1e-5 rather than relative error.
Padding/document/state-restoration comparisons use BF16 full/chunk limits;
future-change control compares prefix bitwise. Tolerances will not be expanded
after results. An error stops the run; no favorable subset becomes a PASS.

Tests include nonsymmetric nonzero initial state, rectangularK32/V64 case,
beta spanning(0,2), normalized keys, chunk boundary/lengths, final state and
gradient paths. Long-sequence primitive checkT4096. Small complete-network
CPU correctness uses reduced d32,L4,V64; GPU mini-model uses d128,L4,V256,h64
to retain production head dimensions, plus scaleS streaming confirmation on a
short prompt. Right padding is supported per call; shared packed-document
boundaries and row-selective resets at call boundaries are tested. No claim of
arbitrary asynchronous document boundaries inside a single batch call.

## Measurements after correctness passes

Seed12001 for correctness,12002 model weights,12003 synthetic token workload.
Primitive variants use12001+caseindex; gradient probe12004; optimizer diagnostic
IDs use independent fixed generator12005, identical across A/B despite different
parameter-initialization RNG consumption.
No real text/data/weights, no tuning. Tokenizer is shared reversible byte codec
with V32768 interface; random full-vocabulary IDs provide load, not text quality.

Performance order: lengths128,512,1024,2048,4096; batch1 thenbatch2 at each length;
alternate A/B first by cell parity. Reserve same context/batch/token schedule.
Prefill measures whole model including full-vocabulary logits and building state.
Decode measures8 teacher-forced one-token forwards with same prefill state,
reports per-token latency; all synthetic decode inputs identical across arms.
Unmasked CUDA BF16/FP16 attention explicitly selects native SDPA FLASH_ATTENTION;
masked/cached multi-token correctness and FP32 calls select SDPA MATH. No silent
backend fallback; unsupported selected Flash kernel is a recorded stop. The
performance cells use unmasked full prefill or one-token all-valid cached decode,
so both A and B use the same forced Flash attention backend there.
Functional KV concatenation and recurrent/conv updates are included.
One warmup,3 repeated synchronized wall timings per cell; CUDA events also retained
where appropriate. Repeated observations are not independent model replications.
No quality/energy claim. Record median/range,raw values, tokens/sec, allocated/
reserved peaks, tensor state bytes and clock/temperature snapshots.

Forward/backward and optimizer diagnostics useT128,b1 only, FP32 parameter storage
with BF16 autocast. Three forward/backward repetitions, no optimizer update until
one separately timed AdamW step per arm. Not training or convergence evidence;
no multi-context backward sweep. AdamWlr1e-4,foreachFalse, same synthetic loss.
Moments initialize on this single step; its time includes first allocation.

## Memory and wall budget / stops

Total GPU-worker lifespan<=600s under independent parent watchdog, starting before
torch CUDA initialization and FLA import; JIT/autotune/validation/warmup included.
Cooperative deadline at570s reserves30s for flush/cleanup. Each row is atomically
or append-flushed. Parent enforces SIGTERM then bounded SIGKILL and preserves
stdout/stderr, telemetry, partial rows and INCOMPLETE. Never overwrite run IDs.

CUDA caching-allocator cap4608MiB via set_per_process_memory_fraction before
tensor allocations, plus explicit allocated/peak checks. It excludes driver/
non-PyTorch allocations, so telemetry is retained. Require at least5120MiB free
at intake and immediately before first model creation. OOM/kernel incompatibility/failed numerical gate => stop,
retain error/traceback and NO-GO (or REFERENCE_ONLY if dependency unavailable
before optimized execution). No retry, alternate kernel installation, smaller
post-hoc workload or extended budget after failure. Budget cutoff=>INCOMPLETE.

Memory planning: one BF16 S inference model~133MiB weights; logits atb2/T4096
512MiB; A BF16KV48MiB, B12MiB+~2.25MiBFP32state; transient activations/scratch
and allocator reserve additional. Models measured one at a time; no CPU-stored
duplicate GPU model. T128 diagnostic FP32weights/grad+FP32moments~1.04GiB plus
short activations. Primitive/tiny-network tests precedeS workloads. These are
estimates, not authorization to ignore the4608MiB limit.

## Decision rule

OPTIMIZED_PASS/ENGINEERING GO only if optimized B runs onSM89, every correctness
gate passes, realS streaming works, both models finish planned timing matrix and
diagnostics with finite/stable results, memory/deadline limits honored and backend
is identified. Stable timings require positive durations,3samples, no nonfinite
outputs and max/min<=2.0 in each warmed timing vector (descriptive engineering
criterion, not a speed hypothesis). Clock/thermal changes disclosed. Slower B
does not itself imply NO-GO. Missing measurements/failing gates are not PASS.

REFERENCE_ONLY is not OPTIMIZED_PASS; no scan-versus-SDPA architecture speed claim.
No full learning, extra seeds, retrospective threshold changes, old checkpoint
edits or push. Next actions are documented; further GPU campaigns are not automatic.
