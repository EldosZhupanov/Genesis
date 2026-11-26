# GENESIS Repository Map (Physical-to-Logical Architecture)

This document maps the **actual physical repository** onto the **target logical GENESIS architecture**. No frozen scientific directories were moved or duplicated (`ADR-003`), preserving all Python imports, `Path(__file__).parents` calculations, SHA256 manifests, and 346 existing local Markdown links. Empty placeholder directories (`benchmarks/`, `artifacts/`) were deliberately **not** created.

## 1. Complete Directory Map

| Physical Path | Logical Target Role | Mutability Tier | Contents & Purpose |
|---|---|---|---|
| [`AGENTS.md`](../../AGENTS.md) | Canonical Agent Instructions | Tier 2 (Governed) | Single source of truth for all AI agents + preserved 2026-11-16 rules |
| [`CLAUDE.md`](../../CLAUDE.md), [`GEMINI.md`](../../GEMINI.md) | Tool Adapters | Governed | Thin entry adapters pointing strictly to `AGENTS.md` |
| [`README.md`](../../README.md), [`README.ru.md`](../../README.ru.md) | Project Front Doors | Tier 2 / Governed | English & Russian research-grade project overviews |
| [`CONTRIBUTING.md`](../../CONTRIBUTING.md), [`SECURITY.md`](../../SECURITY.md), [`CHANGELOG.md`](../../CHANGELOG.md) | Project Governance | Governed | Contribution rules, security/secret policy, changelog |
| [`pyproject.toml`](../../pyproject.toml), [`requirements-lock.txt`](../../requirements-lock.txt), [`.gitattributes`](../../.gitattributes) | Packaging & Provenance | Tier 1 (Frozen) | Package config (`genesis-lab`), pinned CUDA env lockfile, CSV CRLF attrs |
| [`.gitignore`](../../.gitignore) | Git Hygiene | Tier 2 (Governed) | Original 5 exclusions + secret/temp/cache rules (preserves `results/`) |
| [`.github/`](../../.github/workflows/ci.yml) | CI & Issue/PR Governance | Governed | Safe CPU-only GitHub Actions CI, hypothesis/experiment/bug templates, PR template |
| [`.agents/`](../../.agents/README.md) | Universal Agent Context | Governed | `PROJECT_CONTEXT.md`, `CURRENT_STATE.md`, `HANDOFF.md`, `TASKS.md`, `WORKFLOW.md`, `RESEARCH_RULES.md`, and 10 instruction-only files in `.agents/roles/` |
| [`docs/`](../audit/INITIAL_REPOSITORY_AUDIT.md) | Engineering, Audit & Architecture Docs | Governed | `audit/`, `architecture/`, `decisions/` (ADRs), `engineering/`, `onboarding/`, `research/` |
| `genesis_lab/` | Legacy GL0 Bench (`src/` gen-0) | Tier 1 (Frozen) | `data.py`, `models.py` (Transformer, GRU, SelectiveSSM, HGM), `run.py`, `analyze.py` |
| `src/genesis/` | Active & Historical Model Library | Tier 1 (Frozen) | `exp001_models.py`, `memory_models.py` (+ components), `baseline_*.py`, `foundation.py`, `foundation_gdn.py`, `foundation_model004.py` |
| `src/benchmarks/` | Benchmark Tasks (logical `benchmarks/`) | Tier 1 (Frozen) | `associative_recall.py` (`OverwriteRecallTask` + independent oracle) |
| `architectures/` | Architecture Specifications | Tier 1 (Frozen) | [`GENESIS_FOUNDATION_SPEC.md`](../../architectures/GENESIS_FOUNDATION_SPEC.md), A/B implementation reports, family READMEs |
| `decisions/` | Legacy Decisions (logical `docs/decisions/`) | Tier 1 (Frozen) | [`DEC-001`](../../decisions/DEC-001-infrastructure-integration.md), [`DEC-002`](../../decisions/DEC-002-mqar-canonical-bench.md) |
| `infrastructure/` | Hardware/Env Snapshot | Tier 1 (Frozen) | [`ENVIRONMENT.md`](../../infrastructure/ENVIRONMENT.md) |
| `configs/` | GL0 Configurations | Tier 1 (Frozen) | `smoke.json`, `pilot_draft.json` (unrun draft) |
| `research/` | Protocols, Literature & Registries | Mixed (Reports Tier 1; Registries Governed) | Frozen gate reports, `foundation_sources/`, `literature/`, `reports/`, `sources/`, `experiments/FOUNDATION-MODEL-PRECISION-001/`, plus canonical [`RESEARCH_LOG_INDEX.md`](../../research/RESEARCH_LOG_INDEX.md), [`EXPERIMENTS_REGISTRY.md`](../../research/EXPERIMENTS_REGISTRY.md), [`SCIENTIFIC_CLAIMS_REGISTRY.md`](../../research/SCIENTIFIC_CLAIMS_REGISTRY.md), [`hypotheses/REGISTRY.md`](../../research/hypotheses/REGISTRY.md) |
| `experiments/` | Frozen Experiment Specs & Reviews | Tier 1 (Frozen) | `EXP-001..003`, 10 `FOUNDATION-*` protocol/config/manifest/review/test directories, `templates/` |
| `scripts/` | Utility Scripts | Tier 1 (Frozen) | `exp002_controls.py`, `verify_exp001_minimal.sh` |
| `tools/` | Harnesses, Audits & Context Tooling | Mixed (Legacy Tier 1; New Governed) | 49 legacy audit/gate scripts + new [`verify_project_context.py`](../../tools/verify_project_context.py), [`agent_context.py`](../../tools/agent_context.py), [`run_cpu_ci.py`](../../tools/run_cpu_ci.py); 2 untracked precision fetchers (`GEN-003`) |
| `tests/` | Test Suites | Tier 1 (Frozen) | 24 top-level test files (+ experiment-local tests inside `experiments/*/tests/` and `results/.../tests/`) |
| `results/` | Raw Evidence, Metrics & Checkpoints | Tier 1 (Frozen) + Tier 3 Untracked | 18 committed result directories + 1 uncommitted `foundation_model_precision_audit_001/` workspace (`GEN-003`) |
| `NOW.md`, `GENESIS_STATUS.md` | Legacy Live-Status Stacks | Tier 1 (Frozen post-`f332d74`) | Historical stacked status summaries retained verbatim; superseded for live updates by `.agents/CURRENT_STATE.md` |

## 2. Model Generation Boundaries (Never Conflate)

1. **Gen 0 (`genesis_lab/models.py`):** Small (~19–22K params) `RecallModel` with `AttentionBlock`, `GRUBlock`, `SelectiveSSMBlock` (not Mamba-2), `HGMBlock` (dense mask local attention + GRU + sigmoid gate).
2. **Gen 1 Draft (`src/genesis/exp001_models.py`):** `EXP001RecallModel` (single-query `OverwriteRecallTask` in `src/benchmarks/associative_recall.py`).
3. **Gen 2 MQAR (`src/genesis/memory_models.py` + `transformer.py`, `delta_memory.py`, `gated_delta.py`, `hybrid.py`, `data_mqar.py`):** 4 budget-matched ~1.10M parameter decoder models for `EXP-001`, reused for `EXP-002` and `EXP-003` (`Transformer` only).
4. **Gen 3 Foundation Scale-S (`src/genesis/foundation.py`, `foundation_gdn.py`):** `FoundationLM` A (69,744,640 params, 12 GQA blocks) and B (68,693,584 params, `[GDN, GDN, GDN, GQA]×3`, negative-eigenvalue extension `beta = 2*sigmoid(b)`).
5. **Gen 4 Gate004 Integration (`src/genesis/foundation_model004.py`):** `Model004` + `Operator004` wrapping exact `FoundationLM` initialization/formulas with explicit dtype/stride checks and independent FP64-accumulated attention/triangular GDN reference.
6. **Diagnostic Policies (`tools/model_precision001.py`):** Precision-island forward/cast policies `P0..P8` on fixed quantized weights; experimental CPU diagnostic only, not a new architecture.

## 3. External Local Paths (Outside Git)

- `/home/eldos/.cache/genesis/` — External authorization records (`authorizations/`), execution records (`execution_records/`), and Triton compile cache seeds (`foundation_kernel_003_deps/`). Never commit Triton `.cubin`/`.llir`/`.ptx` caches to GitHub.
- `/home/eldos/genesis_lab_backups/pre_init_2026-11-26_f332d74/` — Pre-initialization Git bundle and exact SHA256 backup of all 140 uncommitted files.
