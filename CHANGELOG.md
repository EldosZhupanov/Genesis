# Changelog

Chronological milestones verified against Git history (`main` / `research/*`).

## 2026-11-26 — Repository Initialization & Universal Agent Infrastructure (`main`)
- Fast-forwarded `main` cleanly from `ed89fac` to `f332d74be067959d369ddfece0ade5ae2beef3e8` while keeping all 20 `research/*` branches untouched.
- Created external pre-initialization Git bundle and untracked workspace backup (`/home/eldos/genesis_lab_backups/pre_init_2026-11-26_f332d74/`).
- Initialized private GitHub repository `EldosZhupanov/Genesis`.
- Added initial audit (`docs/audit/INITIAL_REPOSITORY_AUDIT.md`), legacy README archive (`docs/audit/LEGACY_README_2026-11-17.md`), protected file inventory (`docs/audit/PROTECTED_FILES_INVENTORY.json`), and security audit (`docs/audit/SECURITY_AUDIT_2026-11-26.md`).
- Established canonical agent governance (`AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `.agents/`, 10 instruction-only roles in `.agents/roles/`).
- Added canonical registries (`research/RESEARCH_LOG_INDEX.md`, `research/hypotheses/REGISTRY.md`, `research/EXPERIMENTS_REGISTRY.md`, `research/SCIENTIFIC_CLAIMS_REGISTRY.md`), ADRs (`ADR-003`, `ADR-004`), repository map, and Gate004 blockers map.
- Added automated context verification (`tools/verify_project_context.py`), onboarding digest (`tools/agent_context.py`), curated CPU runner (`tools/run_cpu_ci.py`), safe CPU-only GitHub Actions CI, and English/Russian READMEs.

## 2026-11-26 — Foundation CPU Precision Diagnostics & Gate004 Preparation (`c193728`..`f332d74`)
- `f332d74`: Preregistered `FOUNDATION-MODEL-PRECISION-UPSTREAM-001` fixed-weight CPU diagnostic protocol (`CONFIG.json`, `PROTOCOL.md`, `AMENDMENT_001.md`).
- `c193728`..`ec1dc0f`: Completed `FOUNDATION-MODEL-GATE004` CPU integration (`Model004`, `Operator004`); identified Model B FP32 full/token streaming divergence and CPU BF16 calibration gap; froze design as `GO_DESIGN_ONLY / NO-GO_PRE_RUN`.

## 2026-11-24..2026-11-26 — Foundation Primitive Qualification (`5b86069`..`8bc3367`)
- `8bc3367` (raw `73c6402`): Completed authorized `FOUNDATION-BF16-001/run001` GPU primitive gate (104/104 comparisons PASS; `OVERALL_PRIMITIVE_GATE = GO` inside `B1/T64/H2/K=V32/chunk64`).
- `be76c58` (raw `e7ec2af`): Completed authorized `FOUNDATION-FP32-BACKWARD-005/run001` GPU FP32 forward/backward primitive gate (48/48 gradient checks PASS).

## 2026-11-17..2026-11-23 — Selection, Diagnostics & Earlier Kernel Gates (`eabd91c`..`cba6999`)
- Foundation A/B/C selection (`6b41653`), Engineering Gate 001 intake stop (`4cee8e4`), CUDA Diagnostic 002 (`134e74e`), Kernel 003 / A001 / A002 FP32 forward PASS (`147f91f`), Missing Stages (`bfb6280`), FP32 Backward 001–003 & JIT Audit 004 (`cba6999`).

## 2026-11-16..2026-11-17 — `GL0`, `EXP-001`, `EXP-002`, Prior Art & `EXP-003` (`828b3d3`..`b9ffc32`)
- `828b3d3`..`ed89fac`: Initial `GL0` 4-model smoke bench qualification.
- `119c093`..`69e1f8e`: `SG-GDN` falsification audit, scientific audit `001` (withdrawing `arXiv:2605.05066`), and `EXP-001` negative 4-model MQAR pilot.
- `5e2738b`..`068c33f`: `EXP-002` narrow Transformer recall PASS / generalized rule FAIL.
- `4b3e1da`..`b9ffc32`: Prior-art audit (0 `POTENTIALLY_NEW`), `EXP-003` graph feasibility (`GO_DESIGN_ONLY`), and Q1 learning pilot (`INCONCLUSIVE`).
