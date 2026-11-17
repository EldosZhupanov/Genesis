# Foundation architecture review — 2026-11-17

Scope: choose an implementable foundation, not demonstrate a new architecture.
No new MQAR series, training, vendor-weight loading, prior-checkpoint changes or
publication was done. Regression tests use existing tiny local fixtures and
temporary checkpoint roundtrips; they do not train or alter retained checkpoints.
EXP-001/002/003 are retained instrument/research checks, not evidence that any
foundation candidate is competitive at language modelling.

## Evidence and counting contract

The [55-row evidence matrix](FOUNDATION_EVIDENCE_MATRIX.csv) separates verified
configuration/code/license facts, our arithmetic, author measurements, projections
and missing information. All quality and throughput numbers below are **author
results**, not independently reproduced GENESIS measurements. Missing evaluation
hardware is recorded as unknown; benchmark accuracy does not imply throughput.

We retrieved complete paper HTML and inspected methods, tables and limitations;
read official cards/configs, license texts and relevant constructor/kernel source.
[Manifests](foundation_sources/README.md) pin revisions, URLs and SHA256. No remote
Python was imported or executed; no weights or datasets were downloaded. Our
source-derived counts are not a checkpoint tensor-by-tensor loading audit.

Use three distinct quantities: all learned parameters, selected-per-token
parameters, and full exported checkpoint contents. Embedding conventions differ
between papers. A selected expert saves arithmetic but all expert weights still
require storage. MTP, vision, n-gram tables, quantization scales and buffers can
change an exported checkpoint's size. HF parameter metadata is an inventory aid,
not a universal packed-weight byte-count oracle.

## 1. OLMo Hybrid 7B

Primary: [paper v4](https://arxiv.org/html/2604.03444v4),
[pinned base card](https://huggingface.co/allenai/Olmo-Hybrid-7B/blob/4f1cc566f9fdf3ce68da2ab6a788a83d89896dcf/README.md),
[config](foundation_sources/olmo_config.json),
[official training script](https://github.com/allenai/OLMo-core/blob/704625ad94a7c8bc93f9bea7a0b865b9a0c3d44e/src/scripts/official/OLMo-hybrid/OLMo-hybrid-7B-pretrain.py).

The release is dense FFN: 32 blocks, 24 GDN and 8 full-attention, width3840,
FFN11008. Global layers have **30 query and30 KV heads: MHA, not GQA**.
GDN has30 heads, key96/value192, short conv4, negative eigenvalues enabled.
The long-context base config uses DroPE, not our proposed RoPE baseline.

Our constructor arithmetic exactly matches **7,430,870,688** exported parameters;
all are dense/available each token. Subtracting one embedding table gives
7,045,519,008; subtracting both gives6,660,167,328. The paper's descriptive
nonembedding wording and appendix formula are not fully consistent. We retain
explicit totals rather than resolve this by guessing.

There is also a specification caveat: Definition1 writes an unscaled value term
with a `2β` erasure, while the pinned FLA/HF implementation scales both correction
terms by β and optionally doubles β. These can be described with reparameterized
values, but literal equality of trained parametrizations is not established here.

Pretraining uses6T tokens, followed by midtraining branches/merging, long-context
training and separate instruct/think posttraining releases. Author claims of35%
fewer tokens at matched CC loss and49% at matched MMLU are **not an isolated
architecture contrast**: data mixture, width/head count and LR schedule changed
against OLMo3-7B (AppendixA.1). Table9's8.2K versus8.0K initial TPS uses128H100
and different widths; per-device/aggregate convention is not independently fixed.

The card links Dolma3, Dolci, stage checkpoints and OLMo-core scripts; code and
weights are Apache2. FLA is MIT. This is the strongest **reproducibility reference
in this shortlist**, not a claim of highest quality. Individual dataset rights
still apply. We did not download all stages/data or establish complete log access.
Reported training used512GPUs, changing H100 to B200. Native Transformers and
FLA serving/training paths exist; local optimized execution remains unverified.

## 2. Kimi Linear

Primary: [paper v2](https://arxiv.org/html/2510.26692v2),
[pinned card](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/e1df551a447157d4658b573f9a695d57658590e9/README.md),
[config](foundation_sources/kimi_linear_config.json),
[official code](https://github.com/MoonshotAI/Kimi-Linear/tree/8c1d85eb6b5f8fcefb15758691b0ce50b0827ce3).

27 blocks contain20 Kimi Delta Attention layers and7 NoPE MLA layers. Width2304;
one dense FFN then26 MoE layers,256 routed/top8 plus1 shared expert, expert
width1024. KDA has32 heads of128. Unlike scalar GDN it has channelwise decay.
Using key-by-value orientation, its core is
`S_t=(I−β_t k_t k_tᵀ) diag(α_t) S_(t−1)+β_t k_t v_tᵀ`.
Chunkwise diagonal-plus-low-rank/WY evaluation is part of the acceleration method.

Static constructors reproduce49,122,681,728 export parameters. Under our
both-embedding convention active=3,484,459,904; excluding input embedding gives
3,106,972,544. Thus the48B-A3B name is not an exact common-convention count.
MLA latent width512 saves cache only in an absorbed serving path; a reference
implementation may expand K/V. Hybrid global cache still grows with context.

Main controlled tables compare48B-A3B models at1.4T tokens; the released model
has5.7T plus posttraining. Table3 MMLU: MLA71.6/GDN-H72.2/Kimi73.8; EvalPlus:
59.5/63.1/60.2. Kimi does not win every task. The6.3×1M-context headline includes
**theoretical batch reallocation** (§6.3); batch1 Figure7 labels2.2× decoding, while §6.3 says2.3×;1M prefill is2.9×.
The paper itself mixes figure/text figures. GPU/TP details for this speed plot
were not recovered. Do not turn it into a portable sixfold result.

Weights/card and repository are MIT. KDA kernels and serving integration are
released; complete pretraining corpus/order, optimizer states and production
training system are not established open. FlashKDA's SM90+ path excludes our
Ada GPU; FLA fallback is a separate qualification target. BF16 full weights
require about98GB decimal before cache/workspaces, regardless of3B active.

## 3. Kimi K3

Primary: [paper v2](https://arxiv.org/html/2607.24653v2),
[pinned card](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/README.md),
[config](foundation_sources/kimi_k3_config.json),
[weight license](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/LICENSE).

Author count:2.78T total/104.2B active. Config:93 blocks,69 KDA+24 gated NoPE
MLA, width7168; first dense and92 latent-MoE,896 routed/top16 plus2 shared,
latent width3584/expert3072, SiTU-GLU. AttnRes modifies depth aggregation;
MoonViTv2 adds vision. KDA uses96 heads of128, MLA latent512. These components
are materially more complex than candidateC, not merely a bigger copy ofB.

Reported recipe combines per-head Muon, context extension, SFT/RL, on-policy
distillation and routed-expert MXFP4 QAT. Checked sources do not disclose enough
total token/hardware/training-state detail for full pretraining reproduction.
Paper MTP and exported `num_nextn_predict_layers=0` must not be conflated.

Author GPQA Diamond93.5% and HLEfull43.5% without/56.0% with tools use max
effort, temperature1, top-p.95 single-turn/1 agentic. Harnesses and hardware
differ across selected comparator evaluations; they are not our controlled test.

Weights and inference code are accessible, but logical parameters are not
independently reconstructed from the packed export here. FlashKDA/MoonEP code
is MIT. **Weights are custom licensed**: MaaS businesses above$20M affiliated
annual revenue need a separate agreement; branding thresholds and exceptions
also apply. This is not MIT-weight licensing. It is an industrial-scale reference,
not a feasible full model on6GB or a complete open training recipe.

## 4. Qwen3.8-Next: exact identity is Qwen3.8-Flash-Next

Primary: [paper v1](https://arxiv.org/html/2608.30320v1),
[pinned card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/README.md),
[config](foundation_sources/qwen38_config.json),
[license](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/LICENSE).

Do not substitute Qwen3-Next80B. Internal config type is `qwen4_exp`. There are
48 blocks:36 GDN+12 Qwen Sparse Attention, width2560;512 routed/top10 plus1
shared expert of width640. GDN has16 key/48 value heads of128; QSA24 query/2KV
heads of256, compressed index ratio4 and2048 selected tokens. GatedResidual
has4 branches/bottleneck320. The sparse attention archive **retains historical
K/V**; selecting fewer reads does not eliminate linear cache storage.

The125B/6B headline excludes the additional~51B host n-gram lookup tables.
HF metadata reports179,999,981,424 BF16 elements plus35 integer buffers. Our
partial text/ngram/vision reconstruction leaves an unresolved MTP/export
remainder; the card's nominal4BMTP is not an exact reconciliation. N-gram tables
alone are~102GB BF16, so CPU offload does not make this a16GB laptop design.

The paper reports Muon/AdamW, embedding/gating changes and QSA continued
training; controlled ablations use25B-A3B at400B+80B tokens, not the full model.
Table11 **base** MMLU90.36 versus90.43 and MMLU-Pro73.23 versus70.90 compare
Qwen3.5-397B-A17B. MMLU uses5shot; Pro5shotCoT; EvalPlus0shot mean. Its
SWE-bench-Pretrain patch-similarity score is not a resolved-issue rate.

FlashQLA is MIT and native Transformers code exists. Its documented kernel
targets start at SM90, excluding SM89. Full training code, data/order and
intermediate optimizer checkpoints were not verified released. **Weights use
Qwen Community1.0**, requiring commercial licensing for covered MaaS/AI Work
Assistant business uses, with internal-use exceptions and branding conditions.
Do not label these weights Apache2 by analogy with earlier Qwen models.

## 5. Nemotron 3 Super

Primary: [paper v1](https://arxiv.org/html/2604.12374v1),
[pinned BF16 base card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-Base-BF16/blob/b4cc202094ea3644bc4461c9fe58ec8b6a3695eb/README.md),
[config](foundation_sources/nemotron_config.json),
[NeMo code](https://github.com/NVIDIA-NeMo/Nemotron/tree/a121b64f95f31c0eced9179240ab1fe1bd2c12c2).

88 means **standalone blocks**:40 Mamba2,40 latent-MoE and8 GQA. Width4096,
GQA32 query/2KV heads128. Mamba2 has128 heads64, state128,8 groups and FP32
SSM cache. MoE has512 routed/top22, latent1024, expert2688 and full-width shared
expert5376. These experts use **ReLU² and two matrices**, not SwiGLU's three.
The latent projection reduces expert communication/computation dimensionality.

Independent constructor arithmetic: main120,668,687,360, MTP2,942,324,736,
reported export123,611,012,096. HF also lists20,992 F32
router correction-bias **buffer** elements (41blocks×512), excluded from learned
parameter totals. Dtype element inventory and trainable counts therefore differ.
Authors count12.7B active including embeddings/12.1B
excluding them. MTP speculative speed depends on accepted drafts and workload.

Reported25T pretraining uses AdamW/NVFP4; long-context phase adds51B tokens;
SFT/RLVR/RLHF are separate. The base card gives MMLU86.01 versus81/81 for
Ling-flash-base-2.0/GLM-4.5-Air-Base (5shot), not GPT-OSS/Qwen. The throughput
claim2.2×GPT-OSS/7.5×Qwen uses B200,8k input/64k output, best serving backend,
and **different quantization formats**. It does not isolate architecture.

Code is Apache2; weights use the commercial-permitting
[NVIDIA Nemotron Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/),
with distribution/notices and other terms. Major training datasets and recipes
are released; complete25T/state/evaluation replay is not established. Some
evaluation infrastructure is internal. BF16 stacks list Ampere/Hopper/Blackwell;
native NVFP4 acceleration is Blackwell, not our RTX4050.

## 6. DeepSeek-V3 — original release

Primary: [paper v2](https://arxiv.org/html/2412.19437v2),
[pinned card](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/README.md),
[config](foundation_sources/deepseek_config.json),
[official inference source](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py).

61 layers, width7168:3 dense FFNs then58 MoE,256 routed/top8 plus1 shared,
expert2048. MLA compresses query through1536 and KV through512; separate64
RoPE dimensions preserve position information. In an absorbed path KV storage
is `(512+64)` values per token/layer, rather than expanded per-head K/V.
Routing has group limits and expert-bias balancing; a small sequence auxiliary
loss remains, so “aux-loss-free” does not mean no auxiliary term anywhere.

Static arithmetic gives main671,026,419,200/active37,552,297,472 under our
embedding convention. HF684,489,845,504 includes MTP and exported duplicate
embeddings. The familiar671B does not describe all downloaded contents.

Authors report14.8T tokens and2.664M pretraining/2.788M total H800 GPU-hours,
using2048 H800, FP8, then SFT/RL. These are reported execution costs, excluding
broader ablation/data work, not GPU-hours inferred from our FLOPs. Card base
MMLU87.1 is5shot; chat MMLU88.5/GPQA Diamond59.1 are a different model/protocol.

Base/chat/MTP weights and inference components are released; full corpus,
production training pipeline and optimizer-stage replay are not. Code is MIT;
[original model weights](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/LICENSE-MODEL)
use custom DeepSeek Model License1.0, allowing commercial use with restrictions.
Do not import later R1/MIT licensing into this exact snapshot. MLA and MoE have
optimized distributed support, but no local full-model feasibility.

## 7. Gated Delta Networks

Primary: [ICLR2025 paper v3](https://arxiv.org/html/2412.06464v3),
[author repository](https://github.com/NVlabs/GatedDeltaNet/tree/b53d6d3a161267432a79c1c04af69fa52bddc921),
[MIT FLA implementation](https://github.com/fla-org/flash-linear-attention/blob/7edb579d636139df2b31df580d497928121d35d4/fla/layers/gated_deltanet.py).

For unit keys and value-by-key state:
`S_t=α_t S_(t−1)+β_t(v_t−α_t S_(t−1)k_t)k_tᵀ`, original α,β in(0,1).
Unlike simple decay, correction overwrites the key direction while retaining
orthogonal associations. Finite-precision fixed state still has finite capacity.
WY/chunk evaluation and recurrent decoding are different execution paths.

The paper includes400M/1.3B dense-FFN models and already proposes GDN+SWA(H1)
and Mamba2+GDN+SWA(H2). The1.3B study trains100B FineWeb-Edu tokens at4k,
SWA2k, AdamW LR4e−4. Retrieval-table mean is37.0 Transformer++/39.0H1/40.1H2.
Figure3 kernel tests use oneH100 and fixed32k tokens across length/batch pairs.
These are neither GENESIS results nor evidence for unlimited exact recall.

Original NVlabs code is **NVIDIA noncommercial**, and its FAQ says no trained
weights supplied; the released loader differs from the paper's main data.
The separate FLA implementation/kernels are MIT. This gives an implementable
permissive route without treating the original code license as commercial.

## Published operator map

These are structural equations, not substitutes for each paper's complete
normalization, precision and training specification. Source links above and
pinned constructors in the manifest define the exact variants.

- **Dense/GQA:** `softmax(causal(QKᵀ/√dh))V`; GQA shares K/V across query heads.
  Ordinary SwiGLU is `Wdown[SiLU(Wgate x)⊙Wup x]`.
- **MLA (DeepSeek, Kimi):** `cKV=W_DKV x`, `q=W_UQ Norm(W_DQ x)`;
  `kC=W_UK cKV`, `v=W_UV cKV`, with separate rotary qR/kR where enabled.
  If q_lora_rank is None, use direct `q=W_Q x`, as in Kimi Linear.
  Scores combine content and rotary inner products. Absorbing W_UK/W_UV permits
  caching latent cKV and kR. Kimi's NoPE variant omits the rotary transformation, while exported code
  retains an additional64-dimensional shared-key branch; an absorbed cache may
  therefore retain512+64 values, not512 alone.
- **Mamba2 (Nemotron):** per head `S_t=α_t S_(t−1)+v_t k_tᵀ`, `y_t=S_t q_t`,
  with selective input projections, gates/convolutions and an output skip; SSD
  supplies chunkwise parallel evaluation. It does not apply GDN's key-directed
  delta correction. This equation is a core abstraction, not the whole layer.
- **GDN (OLMo, Qwen, original):** scalar decay and rank-one correction as in§7;
  original β∈(0,1) versus negative-eigenvalue variants β∈(0,2). Qwen groups more
  value heads per key head. OLMo paper/code parametrization caveat is retained.
- **KDA (Kimi):** channelwise diagonal decay, then key-directed delta update as
  in§2. K3 retains this family while changing the surrounding block and gates.
- **Sparse/latent MoE:** ordinary `Σ_topk p_i E_i(x)+Σshared E_s(x)` becomes
  `U Norm(Σ_topk p_i E_i(Dx))+Σshared E_s(x)` in normalized K3 latent routing;
  Nemotron uses its own latent normalization/layout. Routed dimensionality is
  distinct from full residual width. K3 SiTU gate is `β1 tanh(z/β1)σ(z)` and up
  branch `β2 tanh(u/β2)` (config4/25); Nemotron uses ReLU² with two matrices.
- **QSA:** compressed-index scores select causal microblocks; softmax attention
  is evaluated over selected original K/V. Index compression is not KV eviction.
  GatedResidual combines multiple residual streams using learned, input-dependent
  mixing; its full routing equations are in the Qwen paper, not reconstructed
  as a new GENESIS component here.
- **AttnRes (K3):** a layer reads a softmax-weighted mixture of earlier depth
  representations instead of only a fixed additive residual. Exact blockwise
  normalization and routing are defined by the linked K3 implementation.

## Cross-model conclusions and unresolved checks

| Question | Evidence-based answer |
|---|---|
| Is GDN+attention new? | No. GDN-H, OLMo Hybrid and later hybrids already implement it. |
| Does MoE active count determine training RAM? | No; optimizer/master weights cover total trainable parameters. |
| Is any listed vendor speedup independently established here? | No. Hardware, batch, quantization and baseline vary. |
| Is fixed recurrent state enough for lossless arbitrary history? | No finite-precision capacity guarantee; global layers still retain KV. |
| Best source to reproduce a dense hybrid recipe? | OLMo Hybrid, with its actual MHA/DroPE and data confounds documented. |
| Does paper arithmetic select a quality winner? | No; GENESIS A/B/C have not been trained or benchmarked. |
| Are all licenses permissive open source? | No. Code, weights and data have separate terms. |

All seven specified IDs resolve to the intended current primary works. Except
GDN's verified ICLR2025 status, this review treats reports as versioned papers;
it does not infer peer-review acceptance from model branding. Complete measured
hardware/precision details that are absent remain unknown, not filled from
similarly named model releases.

A material counterweight: OLMo paper Table7 reports that stable eager serving
on8×A100,TP2,2048-token prompts,16prompts×4samples gave0.5–0.9× its dense
baseline. The author-linked later recovery has not been independently checked.
Consequently B must pass a serving-stability gate, not merely a parameter test.

The next engineering gate is optimized-kernel correctness, streaming/cache
compatibility and an explicitly budgeted language-model comparison. It is not
another automatic MQAR series. See [decision](FOUNDATION_DECISION.md) and
[parameterized specification](../architectures/GENESIS_FOUNDATION_SPEC.md).
