# Foundation decision — 2026-11-17

**Recommend B as the target family: a simple GDN/global-attention hybrid with
dense FFNs. Retain A-GQA as the mandatory engineering baseline and fallback.
Defer C-MoE. No architecture has earned a GENESIS quality/speed advantage.**

This selects a tractable development direction, not an empirically best model.
The [review](FOUNDATION_ARCHITECTURE_REVIEW.md), [evidence matrix](FOUNDATION_EVIDENCE_MATRIX.csv)
and [specification/cost tables](../architectures/GENESIS_FOUNDATION_SPEC.md) govern
the details. Existing EXP-001/002/003 evidence is unchanged and does not decide
foundation-model quality. No additional learning experiment was launched.

## Comparison

| Axis | A: dense GQA (MLA optional) | B:3GDN:1GQA +dense FFN | C:B+top2-of8 MoE |
|---|---|---|---|
| Quality evidence | Mature family; our proposed scales untrained | Published hybrid evidence, but data/recipe effects and serving issues remain | Published industrial MoE results do not validate our smaller C |
| Compute | All FFNs active; quadratic global prefill | Fewer global layers; recurrent chunk overhead needs actual measurement | Selected FFN arithmetic similar toB; routing/padding/imbalance additional |
| Inference memory | Linear KV; GQA already reduces it | About quarterA KV at fixed d/L, plus FP32 state | Same token-mixer cache asB, substantially more resident weights |
| Implementation risk | Lowest; SDPA/FA2 and ordinary FFNs | Medium; kernel, state/reset and serving-stability qualification | High; dispatch/grouped GEMM/balancing and distributed optimizer integration |
| Openness route | Independent implementation on permissive components | OLMo-core Apache2 +FLA MIT; exact recipe is a reference | Permissive component implementations possible; vendor weight terms differ |
| Scaling | DP/TP/PP well established | Head sharding plus recurrent context/state protocols | EP/network and load balance become first-class constraints |
| Local applicability | Small S candidate, not7B scratch | Small S candidate once kernels qualified | Small prototype can fit; no demonstrated benefit justifies first priority |

Our GQA baseline is stronger on cache efficiency than OLMo's MHA comparator.
We cannot transfer OLMo's relative memory/speed figures directly to B versusA.
Nor can we transfer Kimi's KDA/MLA results to scalar-GDN/GQA.

## Recommended now

1. Adopt the minimal B specification as a **target for engineering qualification**;
   use the openly inspectable OLMo Hybrid recipe as a reference, with documented
   differences. Keep A-GQA runnable under the same interface and data contract.
2. Use existing permissive kernels. Inspect and pin FLA/SDPA/FA2 compatibility
   before adding custom Triton/CUDA. Original NVlabs GDN noncommercial code is
   not the selected commercial implementation path.
3. Work at S (~69M A/B parameters) for local fit/correctness checks. CPU/meta
   counts are established; actual GPU allocations and kernel stability are not.
   Model/data/tokenizer ownership and reproducible posttraining are separate
   workstreams, not benefits automatically supplied by a hybrid layer.
4. Preserve a full-A fallback: if B cannot meet correctness, serving stability or
   matched quality/cost requirements, A remains the foundation. Adding more
   modules is not a remedy for a failed comparison.

## Requires an experiment — not authorized as training by this decision

First gate is **engineering**, without learning: compare recurrent/chunk outputs
and gradients at declared precision; test padding/document resets, streaming
state and cache; measure prefill/decode separately on SM89 with synchronized
timings, warmup and peak allocated/reserved memory. Require stable repeatable
execution in the intended serving mode. Do not benchmark a Python GDN loop
against fused SDPA and call that an architectural result.

Only after this gate, propose a bounded natural-language A/B study with shared
tokenizer, data order, validation/checkpoint selection, hyperparameter-selection
budget and declared token counts. Report quality at equal tokens **and** actual
wall/energy/memory, with a separate matched-compute analysis where feasible.
Freeze a maximum acceptable quality loss before results, then compare latency
and cache at target contexts/batches. No new MQAR series is needed to select a
foundation. Do not infer broad reasoning/coding quality from recall tests.

The study budget and acceptance thresholds require a prospective protocol.
This task does not execute it or silently establish favorable thresholds.
Scaling and extra seeds follow only after a measured useful trade-off.

## Deferred

- C: expert count/top-k/balancing and EP only after a demonstrated dense-FFN
  capacity/compute bottleneck and appropriate memory/interconnect. CandidateC's
  active count is not an efficiency certificate.
- MLA as a replacement for GQA: existing kernels can help, but compression,
  absorption, head dimensions and quality must be qualified together.
- KDA/channelwise decay, Mamba2, LatentMoE, MTP, Muon, n-gram tables, AttnRes,
  QSA, multimodality and quantization-aware pretraining are independent later
  interventions. Each has implementation/ablation cost; none belongs in the
  initial foundation merely because a large vendor release uses it.
- Training a multi-billion-parameter foundation from scratch: requires data,
  measured scaling behavior and funded hardware. No credible schedule or GPU
  price is derivable from these paper FLOPs alone.

## Rejected for the current scope

- Full K3/Qwen/Nemotron/DeepSeek architecture assembly on the local6GB device.
- Treating top-k active parameters as weight/optimizer residency or throughput.
- Treating scalar-GDN hybridization as a new architecture or constant-memory
  whole model; treating vendor speedups as independent GENESIS measurements.
- Selecting proprietary/custom-license weights under an assumed Apache/MIT
  license. In particular Qwen3.8-Flash-Next and KimiK3 have commercial conditions;
  original DeepSeekV3 differs from later MIT releases. This review summarizes
  the inspected terms; actual distribution must follow the exact selected license.
- Automatically escalating EXP-001/002/003 to foundation pretraining.

## Resource reality

Available device observed here: RTX4050 Laptop, SM89,6141MiB VRAM; WSL exposes
8939MiB RAM. CUDA build13.0/PyTorch2.13 are installed; no FLA/Transformers/FA
installation or optimized run was performed. FlashKDA/FlashQLA fast paths require
SM90+ and cannot be assumed usable here.

At batch1,T4096 the declared checkpointed training **planning scenarios** are:

| Scale | A total/active | B total/active | C total/active | A/B/C planning GPU GiB |
|---|---|---|---|---|
| S |69.7M/69.7M|68.7M/68.7M|107.7M/68.7M|2.40/2.38/3.13|
| M |356.6M/356.6M|362.1M/362.1M|715.0M/362.3M|8.03/8.13/14.75|
| L |1.485B/1.485B|1.477B/1.477B|3.070B/1.478B|29.57/29.43/59.18|
| XL |6.443B/6.443B|6.406B/6.406B|13.721B/6.407B|123.05/122.37/258.78|

These include16P persistent mixed-AdamW state, a declared heuristic activation
proxy and20% capacity headroom. They are not measured peak VRAM or fit guarantees.
S is a plausible first qualification scale. M already exceeds local GPU memory
in this scenario; offload/quantization changes the contract and would need
measurement. A7B dense model's optimizer/weight state alone is~104GiB.

For independent development, the important asset is a reproducible, trainable,
servable stack with controlled data and measurable quality. B is a reasonable
direction toward that asset. It is not proof that GENESIS can outperform a
frontier model, nor that architecture alone provides a market advantage.

## Handoff for GPT-6

Decision: **B target, A-GQA baseline/fallback, C deferred**. Seven current primary
papers, six pinned cards/configs, eleven official repositories and relevant
constructors/licenses inspected;55 structured evidence rows. Twelve A/B/C
parameter sets checked with closed forms and meta shapes, no model execution.
OLMo/KimiLinear/DeepSeek static constructor totals match HF counts; Nemotron
main+MTP identity independently checked; Qwen MTP split unresolved; K3 logical
packed count not independently reconstructed. OLMo stable-serving penalty and
Kimi figure/text speed discrepancies retained. No new learning, checkpoints,
weight/data downloads or push. Next gate: bounded kernel/serving qualification,
then a separately approved language-model comparison if engineering passes.
