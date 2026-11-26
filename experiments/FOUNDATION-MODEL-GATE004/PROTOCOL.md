# FOUNDATION-MODEL-GATE004 — prospective design v1, 2026-11-26

**GO_DESIGN_ONLY / NO-GO_PRE_RUN. CPU preparation only. No GPU authorization.**
This version freezes a design and its observed CPU blockers, not a launch-ready
campaign. `execute` deliberately refuses before a claim or CUDA/backend import.
Separate prospective correction/review is required to resolve the blockers. Do
not accept an owner approval file as a way to bypass an incomplete design.

## Question, success and falsification

Can each unchanged scale-S A/B model reproduce its own reference logits, cache,
continuation and connected causal-LM gradients using native GQA and official
FLA0.6.0 generic Triton? Quality, learning, advantage and novelty are not tested.
A/B logits are never compared against one another. A remains a full alternative.

Success requires all specified correctness categories, own-weight numerical
comparisons and resource/lifecycle checks to pass before warm timings. One
blocking mismatch, unsupported required mode, real OOM, allocation/free-memory
violation, JIT error or absolute deadline stops the campaign; preserve the first
error, tensors, traceback, stdout/stderr and owned cleanup. Deadline means PARTIAL,
not numerical FAIL. Telemetry failure reduces performance metadata, not a proven
numerical PASS. No retry, resume, extra repetitions, optimizer or training.

This design has not met success criteria: full-scale B fails the initial FP32
full/token threshold and CPU BF16 rounding exceeds draft numerical targets.
Unknown JIT specialization counts also preclude justified launch readiness.

## Exact models and deterministic fixtures

Canonical `src/genesis/foundation.py` is immutable. The new integration subclasses
GDN with the same parameter names, projections, conv, norms and update, and adds
an explicitly supplied official-operator contract. Config is `CONFIG.json`.

| Attribute | A | B |
|---|---:|---:|
| Parameters |69,744,640|68,693,584|
| Blocks / d_model |12 /512|12 /512|
| GQA / GDN blocks |12 /0|3 /9|
| GQA query/KV heads, head dimension |8/2,64|8/2,64|
| GDN heads, K,V |n/a|8,64,64|
| SwiGLU width |1536|1152|
| Vocabulary |32768|32768|

Untied embedding/head, no linear biases, two pre-RMSNorms per block and final
RMSNorm, eps1e-6. Attention has shared head Q/K RMSNorm, RoPE theta10000 without
learned positions. Absolute per-row positions count valid tokens; reset rows
restart at0. B has no RoPE in GDN; layout GDN,GDN,GDN,globalGQA repeated3 times.
GDN q/k/v depthwise conv4 with SiLU; independent q/k L2 norm eps1e-6; gate/output
projections, shared head RMSNorm64, A_log/dt_bias and a/b projections retained.

Counts follow `PA=2Vd+(2L+1)d+L(2d²+2dHkvh+2h+3dm)` and
`PB=2Vd+(2L+1)d+3Patt+9(5d²+2dH+3dc+2H+h)+L3dm`.
Actual constructors/meta tensors independently check these integers. Parameter
matching does not imply equal FLOPs, latency, quality or activation memory.

Use initialization seed40004 only, original normal(.02) initialization and model
constructor order; no optimizer, resampling or learning. `FIXTURES.json` defines
token IDs algorithmically and the mixed-precision weight recipe. No tokenizer
quality claim: the shared byte codec is an engineering codec; synthetic IDs span
the actual vocabulary. Causal-LM loss uses input tokens0..T-1 and targets1..T,
FP32 cross-entropy over all B*T supervised positions, no second target shift.

## Precision and operator contract

BF16 model weights/activations, except A_log/dt_bias FP32; inv_freq/angles FP32.
GDN a/b **linear projections are BF16**, followed by FP32 gate nonlinearities.
`logalpha=-exp(A_log)*softplus(a(x).float()+dt_bias)`, `beta=2sigmoid(b(x).float())`.
Canonical key-by-value state `[B,H,K,V]` FP32:

```
D=exp(logalpha)*Mprev
M=D+beta*k*(v-k^T D)^T
o=q^T M
```

The adapter makes q/k/v/g/beta/h0 contiguous and records before/after strides,
dtype, shape, gate ranges and null state. q/k/v BF16; g/beta/state FP32. It passes
scale1, state_v_first=False, no internal normalization/sigmoid, allow_neg_eigval=False
because beta is already postactivated in(0,2); zero beta/logalpha are padding noops.
No clipping. Chunk64 supports backward; fused recurrent is inference-only.
Static source accepts chunk16/32/64; this design selects64 only.

Native GQA chooses Flash for unmasked BF16, Math for explicit masks/FP32. Cache
continuation with multiple new tokens and padding uses explicit masks and may
be slower; preserve actual backend metadata. No dense mask is called sparse.
TF32 off; no alternative FLA/Gluon/TileLang/TMA dispatch or dependency changes.
Official pinned versions Torch2.13.0+cu130/Triton3.7.1/FLA0.6.0, revision413ad2c.

## References and numerical acceptance status

CPU reference1 uses sequential GDN and native SDPA; reference2 uses independent
triangular GDN and explicit double-accumulated QK/softmax/AV with own masking.
They share model projections/norms/configuration; this does not independently
validate every shared operation. References use identical model weights and
tokens. A `.double()` model still has original FP32 gates/RoPE: it is **not** a
pure FP64 whole-model oracle. Primitive FP64 oracles remain accepted inherited
evidence only in their original scope.

Initial CPU FP32 forward/streaming criterion is elementwise atol2e-5,rtol2e-4;
selected CPU gradient comparisons atol2e-6,rtol.002. Preserve the scale-S B failure
under this criterion. Small-model and A results do not erase it.

Draft BF16 model targets in CONFIG are **not accepted execution tolerances**.
BF16 u=2^-8 and12 layers alone do not bound accumulation: small q/k norms,
normalizations and recurrent feedback can amplify errors. CPU calibration must
separate identical quantized weights vs activation/arithmetic rounding and
CPU-vs-GPU operator error. Current B logit relativeL2 .08744 and selected b-gradient
.34456 exceed draft .05/.15 targets; do not widen targets to call this PASS.
FP32 state dtype alone does not establish FP32 accuracy. A prospective precision
study/error-budget review is a prerequisite to a new execution-ready protocol.

## Required model checks for a future revised campaign

For each model against its own reference: logits; causal suffix perturbation;
full/chunks/token; prefill+8decode; positions/RoPE; batch isolation; state/cache
serialization+restore; KV layout/logical AND unique physical storage; GDN h0None,
zero and continuation; finite loss/gradients; right-padding lengths and zero rows;
reset at call boundaries and synchronous packed-document splits. Compare state
and conv histories as well as logits. No malformed/padded mode receives PASS.

GPU correctness contexts33,65,129; splits65=[31,33,1],129=[63,1,64,1]; batch2
padding lengths65/31 and per-row reset. Token decode uses recurrent no-grad,
prefill/backward chunk. A uses same token/mask/cache workloads. Track all actual
operator input strides and state footprints.

FLA has a packed cu_seqlens API statically, but our model adapter does not expose
it: general asynchronous packed varlen is UNSUPPORTED, not PASS. Right-padding
is modeled by no-op GDN updates, output masking and valid convolution history,
plus GQA masks. Old KV physically remains after reset; isolation is not release.
last_only selects the physical final token; this version rejects last_only on
short-padded rows instead of silently returning zero as the last valid logit.

Gradient smoke B1T65, causal CE, no optimizer and no changes to model weights.
Require every loss-connected parameter to have finite gradient; embedding unused
rows may be zero. Require nonzero embedding-used-row/head/group norms only where
contractually connected. Report all group/global norms. Compare selected embedding,
head, norms, FFN, attention q/k, GDN q/a/b/A_log/dt_bias gradients numerically with
own CPU reference. Save full failures plus fixed coordinate witnesses; connectivity
is NOT full numerical qualification of all parameters or a complete Jacobian.

## Resource proposal and benchmark matrix

`MEMORY_ESTIMATES.csv`/`RESOURCE_ESTIMATE.json` separate parameters, native-dtype
gradients, activation scenarios, logits/loss, masked-attention work, GDN chunks,
KV/old-new coexistence, state/conv, generic workspace64MiB, L2flush256MiB and
safety256MiB. No optimizer/master weights. Scenario totals are not upper bounds.

Draft per-worker allocated cap2GiB, nativefree floor1GiB, reserved slack256MiB,
nonallocator context/library slack256MiB; require at least3.5GiB nativefree at
future intake. Measure allocated/reserved/peak and native driver/runtime bytes
before assertions, throughout and at final state. CUDA context estimate is not a
PyTorch allocation. No fresh GPU/API probe was performed during preparation.

Draft whole2400s, cooperative2280,work2300,ownedcleanup2370; A/B sequential owned
workers, at most1100s work per arm within shared absolute limit. These numbers
are **proposals, not authorized or certified sufficient**. No campaign may start
while count/cost of unvisited specializations remains unjustified. `RESOURCE_ESTIMATE`
gives optimistic/conditional/conservative proxies, not a guaranteed JIT bound.

Future benchmark B1 contexts33,65,129,257,1025; B2 context257;8 teacher-forced fixed
decode tokens each. Same precision/input tokens/masks/warmups2/repeats5. No sampled
generation or changing IDs based on logits. Report warm prefill/decode, forward/
backward separately, CUDA events+wall+sync, tokens/s, memory and cache storage.
Cold compile events cannot enter warm samples. CV>.15 or p95/p50>1.5 means
PERFORMANCE_INCONCLUSIVE: preserve five samples, no opportunistic extra repeats.
Clocks/temperature/power should be bounded independent concurrent telemetry in a
future revised runtime, never a blocking prerequisite for numerical checks. No
energy-efficiency statement from latency or power snapshots.

## Cache, orchestration and phase separation

BF16 source cache1109 hashes/136completegroups/20autotunes checked read-only.
New private seed1108files: only136indices relocated, complete group children
byte-identical,20autotune records unchanged. Excluded one cuda_utils helper.so;
no orphan IR/PTX or incomplete binary admitted. CACHE_SEED preserves exact hashes,
warps/stages/pointertypes/metadata and autotune keys. Old source paths retained as
provenance; NEW index child paths point into NEW private cache only.

K64/H8/model stride/length/nullability keys are new or unknown. A complete CUBIN,
completed autotune and selected runtime kernel are different facts. Exact binary
reuse requires exact runtime specialization hash/CUBIN equality, not kernel name.

Reused owned-process supervisor/logging is versioned, old files unchanged. New
admission allows exactly one A then one B after complete owned reap, same absolute
deadline; never two simultaneously or retry. CPU actual-entrypoint tests use
separate fresh workers and explicit CPU_MOCK_NOT_GPU labels. Single-native-thread
parent has no Torch import. Fault tests preserve stdout/stderr, primary exception,
bounded owned descendant cleanup, late parent observation and unrelated process
survival. Phase-specific tests do not erase old claim/cache/import FAIL records.

An eventual execution-ready version needs CUDA-first actual-device intake,
source-bound external authorization outside Git/cache, exclusive new claim and
source/config/cache/fixture verification before operators. This blocked v1 does
not implement or permit that GPU runtime. Execution manifest has no runnable GPU
command. Independent review may accept this design/diagnosis without granting
PASS_PRE_RUN. No current approval request is warranted.
