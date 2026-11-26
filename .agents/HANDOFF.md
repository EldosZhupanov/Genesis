# Handoff record

Every agent updates this file after completing any substantial task. Never drop facts or substitute guesses; mark anything not tested as `NOT_TESTED` or `UNKNOWN`.

- **Handoff date:** 2026-11-26
- **Prepared by:** Infrastructure & Architecture Audit Agent
- **Target branch / base commit:** `main` fast-forwarded to `f332d74be067959d369ddfece0ade5ae2beef3e8` (all 20 `research/*` branches untouched)
- **Remote repository:** private `https://github.com/EldosZhupanov/Genesis` (`origin`)
- **Gate004 status:** `GO_DESIGN_ONLY` / `NO-GO_PRE_RUN` (`execution_ready=false`, `execution_authorized=false`, no GPU campaign)
- **Active precision study:** `FOUNDATION-MODEL-PRECISION-UPSTREAM-001` (committed `f332d74`; exploratory outputs remain uncommitted and unreviewed, `GEN-003`)

## 1. What was completed

1. **External pre-change backup (Phase 1):** Saved full repository snapshot and git bundle (`genesis_lab_pre_init.bundle`, verified with `git bundle verify`), refs/status/log snapshots, and all 140 untracked working-tree files with SHA256 verification (0 mismatches) to `/home/eldos/genesis_lab_backups/pre_init_2026-11-26_f332d74/`.
2. **Phase 0 repository audit:** Inventoried directory tree, modules, 74 linear commits, 21 branches, 19 result directories, manifests, security posture, and CPU tests; produced [`docs/audit/INITIAL_REPOSITORY_AUDIT.md`](../docs/audit/INITIAL_REPOSITORY_AUDIT.md), [`docs/audit/LEGACY_README_2026-11-17.md`](../docs/audit/LEGACY_README_2026-11-17.md), and [`docs/audit/PROTECTED_FILES_INVENTORY.json`](../docs/audit/PROTECTED_FILES_INVENTORY.json).
3. **Private GitHub repository creation (Phase 2):** Created private repository `EldosZhupanov/Genesis` via `gh` and bound `origin`. Fast-forwarded local `main` from `ed89fac` to `f332d74be067959d369ddfece0ade5ae2beef3e8` without altering any `research/*` branch.
4. **Universal AI-agent context & roles (Phases 3–5):** Integrated [`AGENTS.md`](../AGENTS.md) (preserving all 28 original 2026-11-16 lines verbatim), [`CLAUDE.md`](../CLAUDE.md), [`GEMINI.md`](../GEMINI.md), `.agents/` context files ([`PROJECT_CONTEXT.md`](PROJECT_CONTEXT.md), [`CURRENT_STATE.md`](CURRENT_STATE.md), [`HANDOFF.md`](HANDOFF.md), [`TASKS.md`](TASKS.md), [`WORKFLOW.md`](WORKFLOW.md), [`RESEARCH_RULES.md`](RESEARCH_RULES.md)), [`docs/onboarding/AI_AGENT_ONBOARDING.md`](../docs/onboarding/AI_AGENT_ONBOARDING.md), and 10 role instruction files in `.agents/roles/` (explicitly marked as instruction-only, not an active runtime).
5. **Scientific registries, ADRs, map, Gate004 blockers (Phases 6–7):** Created [`research/RESEARCH_LOG_INDEX.md`](../research/RESEARCH_LOG_INDEX.md), [`research/hypotheses/REGISTRY.md`](../research/hypotheses/REGISTRY.md), [`research/EXPERIMENTS_REGISTRY.md`](../research/EXPERIMENTS_REGISTRY.md), [`research/SCIENTIFIC_CLAIMS_REGISTRY.md`](../research/SCIENTIFIC_CLAIMS_REGISTRY.md), [`docs/decisions/README.md`](../docs/decisions/README.md), [`docs/decisions/ADR-003-repository-governance-and-context-architecture.md`](../docs/decisions/ADR-003-repository-governance-and-context-architecture.md), [`docs/decisions/ADR-004-artifact-storage-and-manifest-provenance.md`](../docs/decisions/ADR-004-artifact-storage-and-manifest-provenance.md), [`docs/architecture/REPOSITORY_MAP.md`](../docs/architecture/REPOSITORY_MAP.md), and [`docs/research/FOUNDATION_GATE004_BLOCKERS.md`](../docs/research/FOUNDATION_GATE004_BLOCKERS.md).
6. **Engineering infrastructure, security, docs, CI, context tools (Phases 8–14):** Added [`SECURITY.md`](../SECURITY.md), [`docs/audit/SECURITY_AUDIT_2026-11-26.md`](../docs/audit/SECURITY_AUDIT_2026-11-26.md), [`docs/engineering/ENVIRONMENT_AND_REPRODUCIBILITY.md`](../docs/engineering/ENVIRONMENT_AND_REPRODUCIBILITY.md), [`docs/engineering/ARTIFACT_STORAGE_POLICY.md`](../docs/engineering/ARTIFACT_STORAGE_POLICY.md), updated [`.gitignore`](../.gitignore), added [`tools/verify_project_context.py`](../tools/verify_project_context.py), [`tools/agent_context.py`](../tools/agent_context.py), [`tools/run_cpu_ci.py`](../tools/run_cpu_ci.py), GitHub Actions CI and templates (`.github/`), [`README.md`](../README.md), [`README.ru.md`](../README.ru.md), [`CONTRIBUTING.md`](../CONTRIBUTING.md), and [`CHANGELOG.md`](../CHANGELOG.md).

## 2. What changed and why

- **Edited existing files (3 only):**
  1. [`AGENTS.md`](../AGENTS.md) — expanded into canonical AI-agent governance manual while retaining original 28 rules verbatim.
  2. [`README.md`](../README.md) — replaced outdated 2026-11-17 overview after archiving exact original bytes to [`docs/audit/LEGACY_README_2026-11-17.md`](../docs/audit/LEGACY_README_2026-11-17.md).
  3. [`.gitignore`](../.gitignore) — retained all 5 original ignore lines verbatim and appended secret/temp/cache rules without hiding any historical evidence.
- **Unchanged Tier-1 files:** All `genesis_lab/`, `src/`, `experiments/`, `results/`, `architectures/`, `configs/`, `decisions/`, `infrastructure/`, `scripts/`, `tests/`, prior `tools/*.py`, prior `research/` reports/CSVs/JSONs, `pyproject.toml`, `requirements-lock.txt`, `.gitattributes`, `NOW.md`, and `GENESIS_STATUS.md` remain byte-identical to `f332d74`.
- **Untracked files preserved on disk:** All 140 untracked files from `FOUNDATION-MODEL-PRECISION-UPSTREAM-001` (`results/foundation_model_precision_audit_001/` and `tools/fetch_precision_*.py`) were left untouched on disk and excluded from staging/commits/push because they are unreviewed and incomplete (`GEN-003`).

## 3. Checks executed and not executed

- **Executed (CPU-only, `CUDA_VISIBLE_DEVICES=''`):**
  - Pre-change manifest & hash audit across historical manifests (`INITIAL_REPOSITORY_AUDIT.md` §6).
  - Secret and blob-size scan across working tree and all 74 Git commits (0 secrets; max blob 12.63 MiB).
  - Curated CPU suite (`python3 tools/run_cpu_ci.py`): 109 selected CPU tests passed (97 Group A + 5 isolated `test_supervisor004.py` + 7 isolated `test_entrypoint004.py`; 1 point-in-time/local-cache test `test_complete_saved_audit_fresh_process_without_ML` explicitly deselected), `py_compile`, imports, `tools/verify_project_context.py`, `tools/agent_context.py --check`, `git diff --check`.
  - Cold-start verification (`12/12` via read-only subagent): [`docs/audit/COLD_START_AUDIT.md`](../docs/audit/COLD_START_AUDIT.md).
  - GitHub push (`main` + 20 `research/*` branches verified matching), GitHub Actions CI run `45821556616` (`success` on `2711558`), GitHub Issues `#1`–`#4`, and final report: [`docs/audit/GENESIS_INFRASTRUCTURE_FINAL_REPORT.md`](../docs/audit/GENESIS_INFRASTRUCTURE_FINAL_REPORT.md).
- **Intentionally NOT executed:**
  - Any GPU/CUDA/Triton-JIT kernels or Gate004 campaign (`execution_ready=false`, `execution_authorized=false`).
  - Any training, optimizer steps, or legacy CUDA/optimizer tests (`tests/test_lab.py`, `experiments/EXP-001/tests/test_memory.py`, `experiments/EXP-002/tests/test_baseline.py`, `experiments/EXP-003/tests/test_learning_pilot.py`).
  - `tools/run_model_precision001.py`, `tools/fetch_precision_registry001.py`, `tools/fetch_precision_upstream001.py`, and consumed `EXECUTE_AFTER_APPROVAL.sh` scripts.

## 4. Decisions made

- Preserved physical file layout verbatim; provided logical navigation in [`docs/architecture/REPOSITORY_MAP.md`](../docs/architecture/REPOSITORY_MAP.md) (`ADR-003`).
- Separated Tier-1 immutable scientific files from the 3 Owner-authorized governance root files (`ADR-004`).
- Excluded the 140 uncommitted precision-audit files from `main` commits pending independent review (`GEN-003`).
- Did **not** select an open-source license; escalated as `GEN-009`.
- Configured GitHub Actions CI using CPU-only PyTorch wheels so `requirements-lock.txt` (`torch==2.13.0` CUDA 13.0) remains untouched.

## 5. Discovered issues and risks

1. **Uncommitted precision diagnostic workspace (`GEN-003`):** Exploratory P8 score = 1.3426 (`exploratory_targets_met = false`), `CPU_STAGE_OVERLAP_OBSERVATION.json` logged overlapping parent processes, and confirmation fixtures `confirmation_17`/`confirmation_33` have not been run.
2. **Supervisor fork/thread constraint:** `experiments/FOUNDATION-MODEL-GATE004/tests/test_supervisor004.py` fails all 5 tests if run in the same `pytest` process after PyTorch spawns worker threads; passes 5/5 in an isolated process (`tools/run_cpu_ci.py` runs it separately).
3. **Gate004 numerical & JIT blockers:** Scale-S Model B fails initial FP32 full/token tolerance (36 elements, max abs `3.7550926e-5`) and exceeds CPU BF16 draft targets (`0.08744` logit rel-L2, `0.34456` b-grad rel-L2); H8/K64/V64/null-state/length JIT compilation counts remain unbounded.
4. **No repository license file:** Public vs private reuse terms remain undefined pending Owner decision (`GEN-009`).
5. **Historical manifest mismatches on live-status files:** Pre-existing `GENESIS_STATUS.md`, `NOW.md`, `research/research_log.md` and the 3 updated governance root files differ at `HEAD` from older snapshots; original freeze-commit bytes remain verified via Git history.

## 6. Remaining tasks

1. **`GEN-003` (ACTIVE, CPU-only):** Review, decide disposition of the uncommitted precision-audit workspace (including third-party upstream downloads), complete confirmation diagnostics under [`research/experiments/FOUNDATION-MODEL-PRECISION-001/PROTOCOL.md`](../research/experiments/FOUNDATION-MODEL-PRECISION-001/PROTOCOL.md), and obtain independent review.
2. **`GEN-004` / `GEN-005` / `GEN-006` / `GEN-007` (BLOCKED):** Isolate FP32 streaming root cause, define prospective revised precision policy/error contract, establish bounded H8/K64/V64 JIT/resource bounds, and finish GPU-capable runtime before requesting Gate004 authorization.
3. **`GEN-008` / `GEN-009` / `GEN-010` / `GEN-012` (PROPOSED):** Errata links, Owner license decision, large-artifact storage decision, and GitHub Project board (`project` scope) / branch protection setup.

## 7. Required reading for the next agent

1. [`AGENTS.md`](../AGENTS.md)
2. [`CURRENT_STATE.md`](CURRENT_STATE.md)
3. [`TASKS.md`](TASKS.md)
4. [`docs/research/FOUNDATION_GATE004_BLOCKERS.md`](../docs/research/FOUNDATION_GATE004_BLOCKERS.md)
5. [`research/experiments/FOUNDATION-MODEL-PRECISION-001/PROTOCOL.md`](../research/experiments/FOUNDATION-MODEL-PRECISION-001/PROTOCOL.md) and [`research/experiments/FOUNDATION-MODEL-PRECISION-001/CONFIG.json`](../research/experiments/FOUNDATION-MODEL-PRECISION-001/CONFIG.json)
6. Quick digest command: `python3 tools/agent_context.py`

## 8. Actions requiring explicit Owner authorization

- Approving or discarding the uncommitted `FOUNDATION-MODEL-PRECISION-UPSTREAM-001` workspace (`GEN-003`, especially third-party upstream copies vs clean run ID).
- Any GPU, CUDA, Triton-JIT execution, Gate004 campaign, training/optimizer run, extra seeds, or cloud compute (`GEN-007`, `AGENTS.md` §5.6).
- Adopting a revised model numerical tolerance or resource budget (`GEN-005`, `GEN-006`).
- Choosing a repository license (`GEN-009`), enabling Git LFS or external artifact storage (`GEN-010`), or expanding `gh` CLI token scopes for GitHub Projects (`GEN-012`).
