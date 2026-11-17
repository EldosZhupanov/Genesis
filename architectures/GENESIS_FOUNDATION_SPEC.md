# GENESIS foundation: parameterized A/B/C design, version1

Status: **analytical proposal, not a trained implementation or novelty claim**.
Chosen as families to investigate; source architecture differences are documented
in the [review](../research/FOUNDATION_ARCHITECTURE_REVIEW.md). These specifications
do not reproduce a vendor checkpoint, even where the components are familiar.

## Common contract and scales

Decoder-only, text-only, vocabulary V=32768, untied input embedding/output head,
no linear biases, two pre-RMSNorms per block and final RMSNorm, SwiGLU FFN.
Head dimension h=64, H=d/64, Hkv=H/4. No learned position embeddings. RoPE on
global attention, causal masking; exact RoPE base/scaling and tokenizer training
data must be frozen with any later training protocol. No inherited language
quality claim for this vocabulary. Precision assumption: BF16 weights/activations,
FP32 recurrent state, mixed-precision AdamW accounting below. Nonlearned buffers
and rotary tables are excluded from parameter totals.

| Scale | d | Blocks L | H/Hkv | A FFN m | B/C FFN m |
|---|---:|---:|---:|---:|---:|
| S |512|12|8/2|1536|1152|
| M |1024|24|16/4|3072|2496|
| L |2048|28|32/8|6144|4800|
| XL |4096|32|64/16|12288|9600|

Widths for B are nearest multiples192 minimizing its parameter discrepancy from
A at fixed d/L. This keeps each C expert width m/3 divisible64. Parameter matching
does **not** match FLOPs or quality. A and B are within5% at every listed scale.

## A — Dense Transformer with GQA; MLA optional

Every block: norm→causal GQA→residual, norm→SwiGLU→residual. Per-head shared
Q/K RMSNorm contributes2h learned scalars per attention block. Q and output are
d×d; K/V each d×(Hkv h). Rotary transformations add no learned parameters.

`Attn(Q,K,V)=softmax(causal(QKᵀ/√h))V`, sharing K/V groups of4 query heads.
`FFN(x)=Wdown[SiLU(Wgate x) ⊙ Wup x]` with intermediate width m.

`Patt=2d²+2dHkv h+2h`, `Pffn=3dm`.
`PA=2Vd+(2L+1)d+L(Patt+3dm)`.

Optional **A-MLA** replaces GQA, rather than stacking both: query compression
rq=d/4, KV compression r=d/8, H heads with64 NoPE key/64 value/32 RoPE dimensions,
RMSNorm on both latent projections. `cKV=W_DKV x`; K/V expand from cKV,
with a separate rotary key. Latent absorption into query/output projections is
needed to use compressed cache without materializing full historical K/V.

`Pmla=d rq+rq H(64+32)+d(r+32)+r H(64+64)+H64d+rq+r`.
Replace Patt in PA. No extra Q/K head norms in this MLA variant. Cache BF16
`2 b N L(r+32)` bytes. Absorbed attention work per decoded token from N old tokens
is `2 L N H(2r+32)` FLOPs, **not** GQA's `4LNHh`; projection work and engine
layout differ. No measured local MLA speed is claimed. A-GQA is the normative
engineering candidate; A-MLA stays optional pending a compatible fast path.

## B — three GDN blocks followed by one global-GQA block

Each four-block group uses GDN,GDN,GDN,GQA, each followed by a dense SwiGLU.
Thus R=3L/4 recurrent and A=L/4 attention blocks. GQA/norm/residual contract
matches A. This is an OLMo-inspired **proposed variant**: original OLMo uses MHA,
different head dimensions, release DroPE, different norm placement and recipe.

Each GDN projects q,k,v and an output gate to d, with H heads of64 and expand_v=1.
q/k/v have depthwise causal convolution width c=4 (no bias), with SiLU; q/k are
L2-normalized with a specified numerical epsilon in a future runtime protocol.
For each head, learned projections a,b and scalar A_log,dt_bias define
`α=exp(−exp(A_log) softplus(a+dt_bias))`, `β=2 sigmoid(b)`.

Value-by-key state and read:

```
S_t = α_t S_(t−1) + β_t (v_t − α_t S_(t−1) k_t) k_tᵀ
o_t = S_t q_t
y_t = Wout [RMSNorm_head(o_t) ⊙ SiLU(g_t)]
```

The output norm has **h shared weights**, not d; both gate projections are d×H.
This matches a realizable FLA layer configuration, not every OLMo setting.
Original GDN uses β in(0,1); our explicitly declared negative-eigenvalue variant
uses(0,2). For a unit key, `I−βkkᵀ` has eigenvalues1−β and1 on its orthogonal
complement, so its norm≤1; with0<α≤1 the homogeneous transition is nonexpansive.
This does not prove low-precision stability, bounded arbitrary inputs, unlimited
capacity or correct long-context language modelling. Do not clip away failures.

`Pgdn=5d²+2dH+3dc+2H+h`.
`PB=2Vd+(2L+1)d+A Patt+R Pgdn+L·3dm`.

FLA provides chunkwise training/prefill and recurrent decode; a Python loop is
only a correctness reference. Checkpointing/cache conversion and padding/reset
semantics must be qualified before any end-to-end training or serving claim.

## C — B token mixers plus sparse MoE

First block has B's dense FFN. Each remaining block replaces the FFN with8
routed experts, top2, plus one always-on shared expert. Every expert is SwiGLU
with width e=m/3. Router has8d weights, no bias; normalized top2 softmax weights
combine routed outputs, with the shared output added. Capacity, dispatch/padding,
balancing loss/controller and coefficient require prospective experimental
selection; no effective production routing recipe has been established here.

`FFN_C(x)=Eshared(x)+Σ_(j in Top2(Wrouter x)) g_j(x) E_j(x)`.

All expert weights: `(8+1)3de=9dm`; selected weights: `(2+1)3de=3dm`.
`PC,total=common+3dm+(L−1)(9dm+8d)`.
`PC,active=common+L·3dm+(L−1)8d`, with common equal to B excluding its FFNs.

Thus C matches B's **selected FFN projections**, while its total FFN weights are
almost3×. This design is not Nemotron/K3 LatentMoE. No expert-parallel network is
needed for a tiny single-GPU implementation, but irregular routing/grouped GEMM
can lose against dense GEMMs. Token dropping is not an assumed optimization.

## Counting and calculation provenance

The [calculator](../tools/foundation_costs.py) independently enumerates learned
tensor shapes and closed-form counts. Installed PyTorch `meta` parameters check
all twelve designs without allocating model weights or running a forward pass.
Three official constructor totals also match pinned HF metadata; see retained
[official arithmetic](../results/foundation_selection_001/official_counts.json).

Ptotal includes both embeddings. Pactive includes the entire embeddings and all
shared/nonexpert weights, with selected routed weights only. This conventional
number is not literally the number of scalars read for a token. For FLOPs use
Plinear: selected projection/router/output-head weights, **excluding** input
embedding table lookup, norms, scalar gates and convolution kernels. Vocabulary
projection Vd is included. See generated tables below and `estimates.json`.

## FLOPs: estimates, not GPU-hours

One multiply-add=2 FLOPs; b sequences of T tokens, A global layers, R recurrent
layers, fixed d/h. Forward linear projection work is `2bT Plinear`.
Useful causal attention work (QK and AV over triangular pairs):
`Fatt=2b A Hh T(T+1)`, approximately2bAT²d. Full-square masked computation can
approach4bAT²d; actual FlashAttention tiling, padding and softmax add work.

Sequential GDN **reference arithmetic**:
`Fgdn=bTR(7Hh²+6cd)` for decay, memory correction/read and q/k/v conv. Nonlinear
functions/norm costs are not included. Chunkwise WY solves/materialization add
different work; these figures are not exact optimized-kernel FLOPs or a bound.

Training planning estimate `Ftrain≈3(2bT Plinear+Fatt+Fgdn)` includes backward
as2×forward. Total for D tokens is `D·Ftrain/(bT)`. Activation recomputation,
router sorting, imbalance/padding, collectives, optimizer updates, I/O and retries
are additional. A/B equality of parameter count does not equate any of these.

Decode b=1, prefix length N:
`Fstep≈2Plinear+4A Hh(N+1)+R(7Hh²+6cd)`.
Prefill uses full forward formula above. These are separate from training.
Roofline time is at least the maximum of compute/sustained-compute-rate,
bytes/sustained-memory-bandwidth and communication/network-bandwidth constraints.
This is an optimistic lower envelope, not a throughput prediction. No tok/s or
GPU-hours are inferred from a datasheet peak.

## Memory and GPU planning

All bytes below are for the declared precision, not universal framework behavior.
GiB=2³⁰ bytes, not decimal GB. BF16 weights=2Ptotal. INT4 floor=.5Ptotal excludes
scales, high-precision layers, dequantization workspace and cache.

Mixed AdamW baseline=16Ptotal bytes:2BF16 weights+2BF16 gradients+4FP32 master+
8moments. FP32 gradients make this18P; optimizer implementations vary. Sparse MoE
does not reduce its persistent optimizer state to Pactive. Quantized inference
does not imply equally quantized training states.

Decode GQA KV bytes=`2 b N A Hkv h ·2`, recurrent FP32 state=`4 b R Hh²`, causal
conv state=`2 b R·3dc`. A uses R=0. B/C have a quarter of A's KV at fixed d/L,
**plus** fixed recurrent state, not constant memory for the whole model.

Training activation planning proxy with block checkpointing:

```
boundaries = 2 b T (L+1)d
working block = 2 b T (12d+3m)
GDN chunk states = 4 b ceil(T/64) Hh²       [one recomputed block]
MoE gather/combine = 4 b T k d             [two BF16 buffers]
unfused logits/loss = 6 b T V              [BF16+FP32]
```

This sum is an explicit **heuristic scenario, not an upper/lower bound**. Actual
autograd saved tensors, chunk kernels, fused cross-entropy, checkpoint policy and
allocator fragmentation must be measured. The GPU planning number divides
`16P+activation_proxy` by.8 for20% unused capacity; it is not a fit guarantee.

For batch16 uniform independent top2 routing in C, expected distinct routed
experts=`8[1−(1−2/8)^16]≈7.92`: batched inference can touch nearly all experts.
Weight bandwidth cannot be estimated from one token's active count alone.

## Parallelism and interconnect

| Method | A | B | C |
|---|---|---|---|
| Data parallel | Mature; gradient allreduce | Same; recurrent state is per sequence | Same; expert ownership adds groups |
| Tensor parallel | Shard head/FFN projections; KV-head count limits clean sharding | Also shard recurrent heads; kernel/cache layouts must support it | Grouped expert GEMM and router reductions add integration |
| Pipeline | Block stages; schedule bubbles | Same, state ownership/reset per stage | Imbalanced expert stages can bottleneck |
| Expert parallel | None | None | Expert dispatch/combine all-to-all; high-bandwidth links matter |
| Long-context parallel | Established attention strategies | Requires valid recurrent-state prefix/chunk composition | Both recurrent and expert communication |

DP ring-allreduce per-rank traffic≈`2(n−1)/n · gradient_bytes · Ptotal` per step.
ZeRO3 persistent-state ideal≈`16Ptotal/n`, but largest gathered layer, staging,
activations and communication buffers remain. Pipeline ideal bubble fraction
`(p−1)/(microbatches+p−1)`; not a measured utilization prediction.

C forward dispatch+combine wire payload≈`2bTkd·s` bytes per MoE layer, s=2BF16,
times remote fraction≈1−1/EP. Backward adds comparable traffic (total≈4bTkd·s).
Counting both sending/receiving endpoints doubles these numbers. Metadata,
padding, imbalance and collectives are extra. LatentMoE changes d and is deferred.

Multi-node EP/TP needs measured link bandwidth/latency; NVLink/NVSwitch class
hardware is the sensible large-MoE target. Consumer PCIe-only multi-GPU/CPU
offload is not presumed equivalent. DP can tolerate weaker links with sufficient
accumulation; TP and EP communicate inside the critical path.

## Existing kernels versus new integration

| Feature | Existing route | What remains for GENESIS |
|---|---|---|
| GQA/RoPE/RMSNorm/SwiGLU | PyTorch SDPA; FlashAttention2 | Streaming/cache correctness; backend selection; measured language quality |
| Scalar GDN | MIT FLA chunk and recurrent | FP32-state/reset/padding, training/decode equivalence, supported install |
| Hybrid3:1 | Components available, OLMo reference | GQA variant wiring and serving stability; no new math kernel initially |
| Sparse MoE | Existing grouped GEMM/dispatch frameworks | Router/balancing, inference scheduling, TP/EP/optimizer integration |
| MLA | Existing distributed serving implementations | Verify compressed cache and absorbed kernel for our exact dimensions |
| FlashKDA/FlashQLA | SM90+ vendor fast paths | Cannot assume them on localSM89; do not rebuild without measured need |

FA2 documents Ampere/Ada/Hopper; FA3 is Hopper-specific and FA4 Hopper/Blackwell.
The installed stack has no FLA/Transformers/FlashAttention package qualification.
No proposed foundation kernel was benchmarked. The regression suite includes
existing small CUDA forward/backward smoke tests, without optimizer updates.
New Triton/CUDA development is not
justified by this analytical selection.

## Generated numerical tables

The following tables are derived from the frozen calculator; they contain no
measured model accuracy, speed or full-run GPU memory. Exact integers and token
budgets10B/100B/1T are retained in
[estimates.json](../results/foundation_selection_001/estimates.json).

|Family/scale|Total parameters|Active (our convention)|Meta shapes|
|---|---:|---:|---|
|A/S|69,744,640|69,744,640|PASS|
|B/S|68,693,584|68,693,584|PASS|
|C/S|107,667,024|68,738,640|PASS|
|A/M|356,569,088|356,569,088|PASS|
|B/M|362,098,112|362,098,112|PASS|
|C/M|715,001,280|362,286,528|PASS|
|A/L|1,484,903,936|1,484,903,936|PASS|
|B/L|1,477,162,496|1,477,162,496|PASS|
|C/L|3,070,129,664|1,477,604,864|PASS|
|A/XL|6,442,721,280|6,442,721,280|PASS|
|B/XL|6,406,153,728|6,406,153,728|PASS|
|C/XL|13,720,987,136|6,407,169,536|PASS|

Memory scenario: b=1,T4096, block checkpointing, declared unfused loss.

|Family/scale|BF16 weights GiB|AdamW persistent GiB|Activation proxy GiB|GPU planning GiB|
|---|---:|---:|---:|---:|
|A/S|0.130|1.039|0.883|2.403|
|B/S|0.128|1.024|0.882|2.382|
|C/S|0.201|1.604|0.897|3.127|
|A/M|0.664|5.313|1.109|8.028|
|B/M|0.674|5.396|1.112|8.134|
|C/M|1.332|10.654|1.143|14.747|
|A/L|2.766|22.127|1.531|29.573|
|B/L|2.751|22.011|1.532|29.429|
|C/L|5.719|45.748|1.594|59.178|
|A/XL|12.001|96.004|2.438|123.052|
|B/XL|11.932|95.459|2.438|122.372|
|C/XL|25.557|204.459|2.563|258.778|

Compute and inference storage, b=1. Ftrain/token uses T4096.

|Family/scale|Train GFLOP/token|100B-token train FLOPs (×10¹⁸)|KV GiB4k/32k|Fixed FP32state MiB|Prefill TFLOP4k|Decode GFLOP at32k|
|---|---:|---:|---:|---:|---:|---:|
|A/S|0.469|46.875|0.023/0.188|0.00|0.640|0.911|
|B/S|0.355|35.537|0.006/0.047|1.12|0.485|0.307|
|C/S|0.356|35.564|0.006/0.047|1.12|0.486|0.307|
|A/M|2.542|254.190|0.094/0.750|0.00|3.471|3.867|
|B/M|2.147|214.675|0.023/0.188|4.50|2.931|1.471|
|C/M|2.148|214.788|0.023/0.188|4.50|2.933|1.471|
|A/L|9.916|991.568|0.219/1.750|0.00|13.538|10.352|
|B/L|8.870|886.981|0.055/0.438|10.50|12.110|4.718|
|C/L|8.872|887.246|0.055/0.438|10.50|12.114|4.719|
|A/XL|41.071|4107.141|0.500/4.000|0.00|56.076|29.797|
|B/XL|38.568|3856.761|0.125/1.000|24.00|52.658|16.882|
|C/XL|38.574|3857.370|0.125/1.000|24.00|52.666|16.884|

Optional A-MLA exact shape formulas; no kernel or quality validation.

|Scale|Parameters|Compressed BF16KV GiB4k/32k|
|---|---:|---:|
|S|68,369,152|0.009/0.070|
|M|344,778,752|0.029/0.234|
|L|1,428,036,608|0.062/0.492|
|XL|6,178,525,184|0.133/1.062|

Practical infrastructure interpretation: S is a candidate for a6GB fit test,
not a promise. M already needs about8GiB in the stated training scenario
(prefer a12–16GB device); L about30GiB (48GB-class planning); XL A/B about123GiB
(sharding across e.g.2×80GB plus validated collectives). C raises persistent
memory sharply: C-L about59GiB and C-XL259GiB in this scenario. These are
scenario estimates, not measured allocations or minimum procurement specs.
At T32768 use the separate retained rows; do not reuse4k fit estimates.

Full7B BF16 training states alone are about104.3GiB under16P; the local
6141MiB GPU cannot do that training. Quantization/offload changes the contract
and needs independent measurement. A large open recipe does not supply its
training budget, data rights or effective posttraining automatically.
