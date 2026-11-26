# GENESIS — project context (stable background)

Facts below come from the cited repository documents. Statements of intent are labelled as goals; achieved results are labelled as results. Anything not established is `UNKNOWN` or `NOT_TESTED`. Live status is **only** in [`CURRENT_STATE.md`](CURRENT_STATE.md).

## 1. History (from `research/research_log.md`, `GENESIS_STATUS.md`, `git log`)

| Date (2026) | Stage | Evidence |
|---|---|---|
| 11-16 | **GL0** small memory test bench (Transformer, GRU, SelectiveSSM, HGM); instrument qualified, memory hypothesis not evaluated adequately | `research/GL0_RESULT.md` |
| 11-16 | Falsification-first audit of an external `SG-GDN` draft → NO-GO | `research/HYPODIVE_TRIAGE.md` |
| 11-16 | Research-infrastructure integration (registries, literature matrix) and correction audit (a cited theorem was withdrawn by its author) | `research/audit_001.md`, `decisions/DEC-001-infrastructure-integration.md` |
| 11-16 | **EXP-001** four-model MQAR pilot (Transformer/DeltaNet/Gated DeltaNet/Hybrid, ≈1.10M parameters): negative | `experiments/EXP-001/RESULT.md` |
| 11-17 | **EXP-002** baseline learning: narrow recall learned, general rule not | `experiments/EXP-002/RESULT.md` |
| 11-17 | Prior-art / novelty audit: no claim `POTENTIALLY_NEW` | `research/PRIOR_ART_AUDIT.md` |
| 11-17 | **EXP-003** topology design (`GO_DESIGN_ONLY`) and Q1 learning pilot (inconclusive) | `research/Q1_DESIGN_AUDIT.md`, `research/Q1_LEARNING_PILOT.md` |
| 11-17 | Strategy shift to **foundation architecture selection** (B target, A baseline, C deferred) | `research/FOUNDATION_DECISION.md` |
| 11-18…11-26 | Foundation engineering and kernel gates: engineering gate001, CUDA diagnostic002, kernel003 (+A001/A002), missing-stages, FP32 backward 001/002/003/005, JIT-cache audit004, BF16-001 | `research/FOUNDATION_*.md` |
| 11-26 | **Gate004** (full models A/B) CPU preparation: `GO_DESIGN_ONLY / NO-GO_PRE_RUN` | `research/FOUNDATION_MODEL_GATE004_PREPARATION.md` |
| 11-26 | CPU precision-study preregistration `FOUNDATION-MODEL-PRECISION-UPSTREAM-001` (commit `f332d74`); exploratory outputs left uncommitted | `research/experiments/FOUNDATION-MODEL-PRECISION-001/PROTOCOL.md` |

Initial goal (GL0/EXP-001): test whether delta-rule matrix memory or hybrids help associative recall. Achieved: a qualified, reproducible bench and several negative/inconclusive results; no architectural advantage. Later goal (owner direction 2026-11-17/19): qualify a foundation architecture and its kernels step by step. Achieved so far: small-primitive FP32 and BF16 GPU qualification, CPU reference models A/B, a blocked full-model Gate004 design.

## 2. Scientific goal and the problem

Goal: a reproducible path to strong AI measured by capability, reliability and quality per compute (`research/GENESIS_STRATEGIC_DIRECTION_001.md`). Three layers: **Core** (trainable model), **Training Factory** (data, tokenizer, pretraining, post-training), **Intelligence System** (tools, memory, verification, evaluation). Evidence gates G1–G6 (systems → language A/B → data & scaling → larger model → post-training → agent capability). The project is inside **G1 (systems)**; no later gate has begun.

Problem addressed now: whether architecture B (hybrid of linear-recurrent Gated DeltaNet and global GQA attention) can be run correctly, with bounded memory and time, in the intended precision on the local RTX 4050 (6 GiB), before any language-model comparison with the dense baseline A is meaningful.

## 3. Architectures (distinct generations — never merge by name)

| Generation | Code | What it is |
|---|---|---|
| GL0 | `genesis_lab/models.py` | Tiny Transformer/GRU/SelectiveSSM (not Mamba-2)/HGM; dense local mask; Python scan |
| EXP-001 draft | `src/genesis/exp001_models.py`, `src/benchmarks/associative_recall.py` | Early draft (~102–106K nominal params in `EXP-001/PROTOCOL.md`); NOT the run pilot |
| MQAR bench | `src/genesis/memory_models.py` (+ `transformer.py`, `delta_memory.py`, `gated_delta.py`, `hybrid.py`, `data_mqar.py`) | Four decoder models ≈1.10M parameters, explicit cache/state — actually executed in `EXP-001` pilot (`DEC-002`) |
| EXP-002/003 data | `src/genesis/baseline_*.py`, `experiments/EXP-003/*.py` | Key-dependent recall data, interventions, topology-controlled graphs |
| Foundation A/B | `src/genesis/foundation.py`, `foundation_gdn.py` | Scale S, d=512, 12 blocks, vocab 32768, untied head. **A:** 69,744,640 parameters (12 GQA blocks). **B:** 68,693,584 parameters (GDN, GDN, GDN, GQA ×3) |
| Gate004 | `src/genesis/foundation_model004.py` | Same weights/architecture with an explicit operator adapter and independent reference |

Spec: `architectures/GENESIS_FOUNDATION_SPEC.md`, `architectures/GENESIS_A_IMPLEMENTATION.md`, `architectures/GENESIS_B_IMPLEMENTATION.md`.

## 4. Mathematical basis

Gated delta rule used by the foundation code (key-by-value state `M ∈ R^{K×V}` per head in `foundation.py`/`foundation_gdn.py`/`GENESIS_B_IMPLEMENTATION.md`; note that `GENESIS_FOUNDATION_SPEC.md` writes the exact matrix transpose value-by-key `S = Mᵀ ∈ R^{V×K}`):

```
α_t = exp(−exp(A_log) · softplus(a_t + dt_bias))       (scalar decay, FP32)
β_t = 2 · sigmoid(b_t)                                   (declared extension: β ∈ (0,2))
M_t = α_t M_{t−1} + β_t k_t (v_t − α_t M_{t−1}ᵀ k_t)ᵀ
o_t = M_tᵀ q_t ;  y_t = W_out [ RMSNorm_head(o_t) ⊙ SiLU(g_t) ]
```

(`architectures/GENESIS_FOUNDATION_SPEC.md`; published GDN uses β ∈ (0,1) — the (0,2) variant is GENESIS's declared choice, `src/genesis/foundation.py`.) q/k are L2-normalized after a depthwise causal convolution of width 4 + SiLU. For unit k, the homogeneous transition is non-expansive for 0 < α ≤ 1; this does **not** prove low-precision stability.

Computation forms: sequential `scan` (reference), `triangular_chunk` (independent triangular solve), official FLA chunk/recurrent kernels (generic Triton, v0.6.0, GPU only, tested only on small primitives). Loss for primitive qualification: `mean(output²) + mean(final_state²)`. GQA: 8 query heads / 2 KV heads, head 64, RoPE θ=10000, q/k head RMSNorm, SwiGLU FFN (A width 1536; B width 1152).

## 5. Terminology

- **MQAR** multi-query associative recall (Zoology). **Overwrite** later write to a key replaces its value.
- **GDN** Gated DeltaNet; **WY** compact representation used by chunked delta-rule kernels; **FLA** `flash-linear-attention`.
- **Primitive** one operator (here: chunk-GDN) tested alone. **Gate** a bounded qualification campaign with preregistered acceptance criteria.
- **PASS_PRE_RUN** independent source-bound review that a *prepared* campaign is ready; not an execution result.
- **GO_DESIGN_ONLY / NO-GO_PRE_RUN** design accepted; execution not allowed.
- **Claim (campaign claim)** single-use record that a GPU campaign was started; consumed claims are never reused.
- **Consumed / DO NOT REPLAY** an authorized run already executed once.
- **Scale S/M/L/XL** parameter scales of the A/B/C designs (S ≈ 69M).
- **Private cache / seed** Triton compile caches copied under `/home/eldos/.cache/genesis/` (outside the repository); manifests record their hashes.

## 6. Methodology

Falsification First, Reproducibility First, Evidence Before Claims (`.agents/RESEARCH_RULES.md`). Typical sequence in the history: prospective protocol + config + tests committed → independent read-only pre-run review → (for GPU) exact owner authorization, single campaign with bounded supervisor → raw results committed immutably → CPU replay/audit → result report and next-step proposal (never auto-executed). Independent reviews so far were **agent** reviews, not external peer review.

## 7. Confirmed vs refuted (scope-limited; details in registries)

- Established within scope: instrument qualification (GL0); narrow in-distribution Transformer recall (EXP-002); small FP32 and BF16 chunk-GDN primitive correctness on RTX 4050 for B1/T64/H2/K=V32 (`OVERALL_PRIMITIVE_GATE = GO` only there); CPU reference A/B.
- Refuted/withdrawn/contradicted: see `research/SCIENTIFIC_CLAIMS_REGISTRY.md` section F.
- Open: everything model-level on GPU, language quality, any architecture advantage, EXP-003 topology effect.

## 8. Limits

6141 MiB VRAM; WSL2 free-memory gap; JIT specialization counts unbounded for new shapes; one seed in most learning experiments; consumed final tests; CPU mocks are not GPU evidence; Python scans are references, not performance evidence.

## 9. Relations between components

`src/genesis/foundation_gdn.py` supplies the math oracles used by `tools/*` audits and by `tests/`; `tools/foundation_*` harnesses wrap the oracles and FLA kernels for gate campaigns; `experiments/<ID>/` freezes protocol/config/manifests; `results/<id>/` holds immutable raw evidence and SHA256 manifests; `research/*.md` are reports; later experiments hash earlier ones (`PRESERVED_FILES.json`), so moving or editing files breaks provenance.

## 10. Primary evidence index

See `research/EXPERIMENTS_REGISTRY.md` (per-experiment pointers), `research/SCIENTIFIC_CLAIMS_REGISTRY.md`, `docs/audit/INITIAL_REPOSITORY_AUDIT.md`, `docs/research/FOUNDATION_GATE004_BLOCKERS.md`.
