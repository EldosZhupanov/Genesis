# GENESIS

**Falsification-first neural architecture and foundation-model systems research.**

> **Current Scientific Reality (2026-11-26):** GENESIS is an early-stage research and systems-qualification laboratory. **No trained foundation model, no language-modeling quality result, and no architecture superiority claim exists.** Full-model qualification (**Foundation Model Gate004**) is currently **`GO_DESIGN_ONLY` / `NO-GO_PRE_RUN`**, with no authorized GPU campaign. Small-primitive kernel qualification (`OVERALL_PRIMITIVE_GATE = GO`) holds strictly inside its frozen single-operator test bounds (`B=1, T=64, H=2, K=V=32`) and does **not** establish full-model GPU correctness or performance.

*Read this in Russian: [`README.ru.md`](README.ru.md) · Historical pre-2026-11-26 README archived verbatim at [`docs/audit/LEGACY_README_2026-11-17.md`](docs/audit/LEGACY_README_2026-11-17.md).*

---

## 1. Project Overview

GENESIS began on 2026-11-16 as a small associative-memory benchmark (`GL0`) and evolved on 2026-11-17 into a structured foundation-model systems program ([`research/FOUNDATION_DECISION.md`](research/FOUNDATION_DECISION.md), [`research/GENESIS_STRATEGIC_DIRECTION_001.md`](research/GENESIS_STRATEGIC_DIRECTION_001.md)). The project evaluates whether a hybrid architecture combining **Gated DeltaNet (GDN)** recurrent layers with **Grouped-Query Attention (GQA)** can be qualified with verified numerical precision, bounded memory, and reproducible execution against a dense GQA Transformer baseline on constrained hardware (local NVIDIA RTX 4050 Laptop 6 GiB VRAM, SM89) before any language pretraining begins.

## 2. Research Objective

Build a reproducible, falsifiable technology pipeline for capable AI systems judged by measured capability, reliability, and quality per unit of compute rather than the number of novel modules (`research/GENESIS_STRATEGIC_DIRECTION_001.md`):

1. **GENESIS Core (Active — Gate G1 Systems):** Trainable baseline **A** (Dense GQA Transformer) and candidate **B** (`3 GDN : 1 Global GQA`, dense SwiGLU).
2. **Training Factory (Future — Gates G2–G4):** Versioned licensed corpora, shared real tokenizer, controlled pretraining, scaling analysis.
3. **Intelligence System (Future — Gates G5–G6):** Tool use, external state/memory, verification, and task evaluation.

Only **Gate G1 (Systems)** is currently active. Later tracks have not started.

## 3. Scientific Methodology

GENESIS follows **Falsification First, Reproducibility First, Evidence Before Claims** ([`.agents/RESEARCH_RULES.md`](.agents/RESEARCH_RULES.md)):

- Every claim requires a falsifiable hypothesis, explicit failure criteria, and a preregistered protocol committed before execution.
- Negative, null, partial, and censored outcomes are preserved immutably alongside positive findings.
- Thresholds and tolerances are never widened after observing failures.
- Primitive-kernel PASS ≠ full-model PASS; CPU reference/mock PASS ≠ GPU correctness or speed; parameter equality ≠ compute or quality equality.
- Every GPU execution requires an explicit single-use Owner authorization bound to an exact commit SHA and execution manifest SHA256.

## 4. Architecture Overview

Specification: [`architectures/GENESIS_FOUNDATION_SPEC.md`](architectures/GENESIS_FOUNDATION_SPEC.md).

- **Family A (Mandatory Baseline / Fallback):** Pre-norm decoder Transformer (`d=512, L=12, H=8, H_kv=2, h=64`, SwiGLU FFN `1536`, untied `V=32768`, RoPE `θ=10000`, Q/K head RMSNorm; **69,744,640** parameters at Scale S).
- **Family B (Target Hybrid Candidate):** `12` blocks arranged as `[GDN, GDN, GDN, Global GQA] × 3` with dense SwiGLU (`1152`; **68,693,584** parameters at Scale S).
  - Canonical key-by-value GDN recurrence (`S ∈ ℝ^{K×V}` per head, width-4 causal depthwise conv + SiLU, L2-normalized `q/k`, FP32 scalar gates `α_t = exp(-exp(A_log)·softplus(a_t + dt_bias))` and declared negative-eigenvalue extension `β_t = 2·sigmoid(b_t)`):
    ```text
    S_t = α_t S_{t-1} + β_t k_t (v_t - α_t S_{t-1}^T k_t)^T
    o_t = S_t^T q_t
    ```
- **Family C (Deferred):** B token mixers + top-2-of-8 routed SwiGLU MoE + 1 shared expert (**107.7M** total / **68.7M** active at Scale S). Deferred until a dense-FFN bottleneck is demonstrated.

## 5. Implemented Model Generations

Different generations are intentionally kept separate and must never be conflated by name ([`docs/architecture/REPOSITORY_MAP.md`](docs/architecture/REPOSITORY_MAP.md)):

| Generation | Module(s) | Description & Status |
|---|---|---|
| **Gen 0 (`GL0`)** | `genesis_lab/models.py` | Tiny (~19–22K params) `Transformer`, `GRU`, `SelectiveSSM` (not Mamba-2), `HGM`. Technical instrument PASS; memory hypothesis INCONCLUSIVE. |
| **Gen 1 (`EXP-001` Draft)** | `src/genesis/exp001_models.py` | Early single-query `EXP001RecallModel` + `src/benchmarks/associative_recall.py`. |
| **Gen 2 (`EXP-001..003` MQAR)** | `src/genesis/memory_models.py` (+ components) | ~1.10M-param `Transformer`, `DeltaNet`, `GatedDeltaNet`, `Hybrid`. Negative pilot (`EXP-001`); narrow recall PASS / general rule FAIL (`EXP-002`); Q1 topology effect INCONCLUSIVE (`EXP-003`). |
| **Gen 3 (Foundation Scale-S)** | `src/genesis/foundation.py`, `src/genesis/foundation_gdn.py` | Canonical 69.74M (A) / 68.69M (B) implementations + FP64 `scan`/`triangular_chunk` oracles + explicit FLA `0.6.0` adapter. |
| **Gen 4 (Gate004 Integration)** | `src/genesis/foundation_model004.py` | `Model004` + `Operator004` preserving exact weights/formulas with strict dtype/stride guards and independent attention/GDN references. CPU preparation only. |
| **Diagnostic Policies** | `tools/model_precision001.py` | Fixed-weight CPU precision-island ablation policies (`P0..P8`) for `FOUNDATION-MODEL-PRECISION-UPSTREAM-001`. |

## 6. Research Status (Verified 2026-11-26)

| Program / Gate | Status | Key Facts & Boundaries | Primary Record |
|---|---|---|---|
| `GL0` | Technical PASS; Effect INCONCLUSIVE | 12 tiny GPU runs; 480/480 CPU replay PASS; 0–8.33% accuracy (chance 3.125%) | [`research/GL0_RESULT.md`](research/GL0_RESULT.md) |
| `EXP-001` (4-model MQAR) | Negative Pilot | 0–4/304 correct; 0/38 overwritten keys; 1216/1216 replay PASS | [`experiments/EXP-001/RESULT.md`](experiments/EXP-001/RESULT.md) |
| `EXP-002` (Transformer recall) | Narrow PASS; All-Strata FAIL | Primary `256/256`, query switch `64/64`; unseen bindings **`0/78`**, overwrite **`17/64`** | [`experiments/EXP-002/RESULT.md`](experiments/EXP-002/RESULT.md) |
| `EXP-003` (Q1 topology) | Design PASS; Pilot INCONCLUSIVE | 3-reg 5+5 graph contrast; baseline ID `1072/1072`; A−B = `−9.11 pp` (CI includes 0) | [`research/Q1_LEARNING_PILOT.md`](research/Q1_LEARNING_PILOT.md) |
| `FOUNDATION-CUDA-DIAGNOSTIC-002` | COMPLETE | Exact CUDA free `5072 MiB` (48 MiB below 5120 MiB threshold, 768 MiB paired gap) | [`research/FOUNDATION_CUDA_DIAGNOSTIC_002.md`](research/FOUNDATION_CUDA_DIAGNOSTIC_002.md) |
| `FOUNDATION-FP32-BACKWARD-005` | **PASS** (small primitive) | `B1/T64/H2/K=V32`: 48/48 grads + 16/16 fwd/state PASS vs FP64 oracles, RTX 4050 | [`research/FOUNDATION_FP32_BACKWARD_005.md`](research/FOUNDATION_FP32_BACKWARD_005.md) |
| `FOUNDATION-BF16-001` | **PASS** (small primitive) | Mixed `qkv` BF16 / `gates+h0` FP32: 104/104 checks PASS (`OVERALL_PRIMITIVE_GATE = GO` only here) | [`research/FOUNDATION_BF16_001_RESULT.md`](research/FOUNDATION_BF16_001_RESULT.md) |
| **`FOUNDATION-MODEL-GATE004`** | **`GO_DESIGN_ONLY` / `NO-GO_PRE_RUN`** | Tiny CPU A/B PASS; **Scale-S B FP32 streaming FAIL** (36 logits > `atol=2e-5, rtol=2e-4`, maxabs `3.755e-5`); **CPU BF16 B** logit rel-L2 `0.08744`, `b`-grad rel-L2 `0.34456`; H8/K64/V64 JIT unbounded; **no GPU authorization** | [`docs/research/FOUNDATION_GATE004_BLOCKERS.md`](docs/research/FOUNDATION_GATE004_BLOCKERS.md) |
| `FOUNDATION-MODEL-PRECISION-UPSTREAM-001` | **ACTIVE** (Preregistered CPU) | Committed protocol (`f332d74`); preliminary exploratory outputs exist locally uncommitted & unreviewed (`GEN-003`) | [`research/experiments/FOUNDATION-MODEL-PRECISION-001/PROTOCOL.md`](research/experiments/FOUNDATION-MODEL-PRECISION-001/PROTOCOL.md) |

## 7. Repository Structure

Full physical-to-logical mapping: [`docs/architecture/REPOSITORY_MAP.md`](docs/architecture/REPOSITORY_MAP.md).

```text
Genesis/
├── AGENTS.md                 # Single canonical agent instruction source (with 2026-11-16 rules)
├── CLAUDE.md / GEMINI.md     # Thin tool adapters pointing strictly to AGENTS.md
├── .agents/                  # Live state, handoff, tasks (GEN-NNN), workflow, integrity rules, 10 roles
├── .github/                  # Safe CPU-only GitHub Actions CI + hypothesis/experiment/bug templates
├── architectures/            # Foundation A/B/C specs and implementation reports
├── decisions/ & docs/decisions/  # DEC-001, DEC-002, ADR-003, ADR-004
├── docs/                     # Initial audit, security audit, Gate004 blockers, repo map, onboarding
├── experiments/              # Frozen protocols, configs, manifests, pre-run reviews, tests
├── genesis_lab/ & src/       # Frozen model/data/oracle implementations (never merged across generations)
├── research/                 # Reports, literature audits, verification & hypothesis/experiment/claim registries
├── results/                  # Immutable raw experimental outputs, checkpoints, and SHA256 manifests
├── tests/                    # Test suites (run via curated CPU runner)
└── tools/                    # Audits, harnesses, context verifier, agent digest, CPU CI runner
```

## 8. Environment Setup

Local environment details are pinned in [`pyproject.toml`](pyproject.toml), [`requirements-lock.txt`](requirements-lock.txt), and [`docs/engineering/ENVIRONMENT_AND_REPRODUCIBILITY.md`](docs/engineering/ENVIRONMENT_AND_REPRODUCIBILITY.md) (`Python 3.12.13`, `torch==2.13.0`, `numpy==2.5.4`, `pytest==9.1.1`, `networkx==3.6.1`). Do not overwrite `requirements-lock.txt`.

For a clean CPU-only environment:

```bash
python3 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv/bin/pip install numpy pytest networkx
```

## 9. Safe CPU-Only Quickstart

**Never** run `pytest` blindly across GPU/optimizer tests or execute CUDA/training scripts without Owner authorization. Run only the verified CPU-safe entrypoints:

```bash
# 1. Inspect compact live project context
python3 tools/agent_context.py

# 2. Verify required docs, markdown links, registries, protected manifests, and secrets
python3 tools/verify_project_context.py

# 3. Run full curated CPU verification suite (syntax, imports, verifier, and 109 selected CPU tests)
CUDA_VISIBLE_DEVICES='' .venv/bin/python tools/run_cpu_ci.py
```

## 10. Experiment Registry

All 23 experiments, diagnostics, and audits — with commits, seeds, budgets, hardware, SHA256 manifests, and limitations — are indexed in [`research/EXPERIMENTS_REGISTRY.md`](research/EXPERIMENTS_REGISTRY.md).

- Hypotheses: [`research/hypotheses/REGISTRY.md`](research/hypotheses/REGISTRY.md)
- Scientific Claims vs Falsifications: [`research/SCIENTIFIC_CLAIMS_REGISTRY.md`](research/SCIENTIFIC_CLAIMS_REGISTRY.md)
- Chronological Research Log Index: [`research/RESEARCH_LOG_INDEX.md`](research/RESEARCH_LOG_INDEX.md)

## 11. Reproducibility & Artifact Provenance

- Every experiment freezes source SHA256s (`SOURCE_SHA256.json`) and preserved dependency manifests (`PRESERVED_FILES.json`) prior to execution.
- Consumed GPU runs (`FOUNDATION-KERNEL-003-A001/A002`, `FP32-BACKWARD-001/002/003/005`, `BF16-001`) are strictly **DO NOT REPLAY**.
- Storage and manifest policies are documented in [`docs/engineering/ARTIFACT_STORAGE_POLICY.md`](docs/engineering/ARTIFACT_STORAGE_POLICY.md) and [`docs/decisions/ADR-004-artifact-storage-and-manifest-provenance.md`](docs/decisions/ADR-004-artifact-storage-and-manifest-provenance.md).

## 12. Known Limitations

- Local hardware (`RTX 4050 6 GiB VRAM`) cannot train multi-billion-parameter models (`Scale M` already exceeds ~8 GiB in planning estimates).
- Learning experiments (`EXP-001`, `EXP-002`, `EXP-003-Q1`) used single initialization seeds (`42`); variance across seeds is unmeasured.
- Full-scale Model B currently exhibits FP32 full-vs-token divergence and elevated BF16 rounding error on CPU; root-cause localization is ongoing (`GEN-003`/`GEN-004`).
- Independent reviews recorded in the repository were conducted by read-only AI agents, not external human peer reviewers.

## 13. AI-Agent Onboarding

Incoming AI agents (Claude Code, Gemini CLI, Codex, etc.) must follow [`AGENTS.md`](AGENTS.md) and [`docs/onboarding/AI_AGENT_ONBOARDING.md`](docs/onboarding/AI_AGENT_ONBOARDING.md):

1. Read `AGENTS.md` → `.agents/CURRENT_STATE.md` → `.agents/HANDOFF.md` → `.agents/TASKS.md`.
2. Or run `python3 tools/agent_context.py` for an immediate digest from canonical files.
3. Role instructions under `.agents/roles/` define structured review/execution responsibilities but grant **no** compute or push authority.

## 14. Contribution Guidelines & Scientific Integrity

See [`CONTRIBUTING.md`](CONTRIBUTING.md), [`.agents/RESEARCH_RULES.md`](.agents/RESEARCH_RULES.md), and [`SECURITY.md`](SECURITY.md). Key rules: never modify frozen files, never alter thresholds post hoc, never commit secrets or large binaries (`>10 MiB`), and always update `.agents/HANDOFF.md` after substantive work.

## 15. License Status

**No public open-source or commercial license has been selected for GENESIS yet.** All rights remain reserved by the repository owner (`EldosZhupanov`) pending an explicit licensing decision (`GEN-009` in [`.agents/TASKS.md`](.agents/TASKS.md)). Do not assume or add a license file without Owner authorization.
