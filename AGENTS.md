# AGENTS.md — GENESIS canonical instructions for every AI agent

This is the single canonical instruction file. `CLAUDE.md` and `GEMINI.md` are thin adapters that point here; they must never contain rules that differ from this file. Instruction files grant **no** permissions beyond what this file and the owner's explicit, task-specific authorization state.

## 1. Purpose and scientific mission

GENESIS is a single-owner research laboratory. Mission (owner direction, `research/GENESIS_STRATEGIC_DIRECTION_001.md`): build a *reproducible* technology for developing strong AI, judged by measured capability, reliability and quality per unit of compute — not by number of novel modules. Present engineering target: qualify architecture **B** (3 Gated-DeltaNet blocks : 1 global-GQA block, dense SwiGLU) against the mandatory baseline **A** (dense GQA Transformer). No trained foundation model, no language-quality result and no architecture advantage exists. Do not describe GENESIS otherwise.

Methodology: **Falsification First, Reproducibility First, Evidence Before Claims.**

## 2. Mandatory reading order (do this before any action)

1. This file.
2. `.agents/CURRENT_STATE.md` — the only live status. (`NOW.md`, `GENESIS_STATUS.md`, `research/research_log.md` are frozen historical, append-only text through commit `f332d74`; do not rewrite them. New status goes to `CURRENT_STATE.md`.)
3. `.agents/HANDOFF.md` — what the previous agent did and left open.
4. `.agents/TASKS.md` — task IDs (`GEN-NNN`), status, authorization needs.
5. The protocol and result documents of the task you are about to touch (via `research/EXPERIMENTS_REGISTRY.md`).
6. `.agents/RESEARCH_RULES.md`, `.agents/WORKFLOW.md`, and your role file in `.agents/roles/` if one applies.

Fast path: `python3 tools/agent_context.py` prints a compact digest built from the canonical files and live `git` state. It is a convenience, not a replacement for steps 1–4.

## 3. Sources of reliable context (priority order)

1. Raw evidence under `results/` and its SHA256 manifests.
2. Frozen protocols/configs under `experiments/` and `research/experiments/`.
3. Result reports under `research/` and `experiments/*/RESULT.md`.
4. Registries: `research/hypotheses/REGISTRY.md`, `research/EXPERIMENTS_REGISTRY.md`, `research/SCIENTIFIC_CLAIMS_REGISTRY.md`, `docs/decisions/`.
5. `.agents/CURRENT_STATE.md`, then everything else. Chat history is **not** a source.

If two documents conflict, record the conflict (in `HANDOFF.md` and, if lasting, the relevant registry); do not resolve it by interpretation and do not edit the older document.

## 4. Repository architecture

Physical layout is frozen because manifests, `Path(__file__).parents[...]` roots and Git-based provenance checks depend on it. The logical map is in `docs/architecture/REPOSITORY_MAP.md`. Summary: `genesis_lab/` (GL0), `src/genesis/` and `src/benchmarks/` (later model/data code), `experiments/` (frozen protocols/configs/reviews), `results/` (raw evidence), `research/` (reports, literature, registries), `architectures/`, `decisions/` (legacy DECs) and `docs/decisions/` (new ADRs), `tools/` (audit/gate/verification scripts), `tests/`, `.agents/` (agent context), `docs/`. Do not move or rename files that any manifest or script references.

## 5. Rules

### 5.1 Experiments
- Every experiment has a unique ID, a falsifiable hypothesis with an explicit failure condition, and a protocol **committed before** execution (see `experiments/templates/PROTOCOL_TEMPLATE.md`).
- Record config, seeds, source Git SHA + SHA256 of sources, hardware, budgets. Negative, null and partial results are kept in full.
- A run directory is never overwritten; a correction is a new record with a new ID. A consumed run/claim is never retried or "completed with leftover budget".
- Thresholds, tolerances and acceptance criteria are never changed after observing results.
- A primitive-kernel PASS is **not** a model PASS; a CPU mock is **not** GPU evidence; parameter matching is **not** compute or quality matching.
- Never claim a breakthrough, superiority or novelty without independent, reproducible confirmation.

### 5.2 Changing sources
- Smallest patch; no unrelated cleanup. Do not change mathematical formulas or model architectures for organizational reasons.
- Frozen sources (anything listed in a `SOURCE_SHA256`/`PRESERVED_FILES`/`PROTECTED` manifest, `src/`, `genesis_lab/`, committed `experiments/` and `results/`) are modified only by a new, owner-approved, versioned protocol/amendment — never in place.
- Add new work as new files under a new experiment/tool ID.

### 5.3 Historical artifacts
`experiments/`, committed `results/`, `research/` reports, `NOW.md`, `GENESIS_STATUS.md`, checkpoints and manifests are evidence. Do not edit, move, delete, re-hash or "fix" them. Errata are additive documents that link to the original. `python3 tools/verify_project_context.py` must stay green.

### 5.4 Git
- Non-interactive commands only. No force-push, no history rewrite, no `reset --hard`/`checkout --` over other people's work.
- Stage **explicit paths**; never `git add .` / `-A`. Inspect `git diff --staged` before committing.
- Commit message form: `<area>: <imperative description>`; one logical step per commit; never commit a failing tree.
- The working tree may contain unrelated untracked files of an earlier agent. Preserve them; do not commit them unless a task explicitly says so.
- Never commit secrets, tokens, `.env`, keys, caches, wheels, or checkpoints larger than the storage policy allows (`docs/engineering/ARTIFACT_STORAGE_POLICY.md`).

### 5.5 Tests
- Run only CPU-safe tests unless a GPU run is separately authorized (§5.6): `python3 tools/run_cpu_ci.py` (curated list, `CUDA_VISIBLE_DEVICES=''`).
- Before running any test file, check whether it references CUDA, an optimizer step, subprocess supervision, or the network. Some Gate004 supervisor tests must run in a fresh single-threaded process (the CI runner does this).
- Do not edit a failing scientific test to make it pass. Report failures with exact output.

### 5.6 Compute permission
No GPU/CUDA/Triton-JIT execution, training, optimizer step, extra seeds, cloud or paid service, model/data download, or Gate004 campaign unless the owner gives an **explicit authorization bound to an exact source commit and execution manifest SHA256** (the existing practice: a manifest is frozen, independently reviewed `PASS_PRE_RUN`, then the owner approves one campaign). Authorization is single-use. Existing campaigns marked "DO NOT REPLAY" stay consumed.

### 5.7 Handoff
After any substantial task, update `.agents/HANDOFF.md` (what/why/checks run/checks not run/decisions/risks/next reads), update `.agents/CURRENT_STATE.md` only with facts you verified, and update `.agents/TASKS.md`. Cite evidence paths and commits. Never write a scientific status you did not verify; use `UNKNOWN`/`NOT_RECORDED`/`NOT_TESTED`.

### 5.8 Forbidden
Fabricating evidence, metrics, sources or statuses; changing thresholds post hoc; silent fallback to another backend/precision; relabeling a negative result; deleting failed runs; running a GPU/training job without §5.6; pushing unreviewed research workspaces; choosing a public license; weakening this file; claiming a multi-agent system *runs* because role documents exist (they are instructions only).

### 5.9 Completion criteria
A task is done only when: scope was respected; relevant allowed checks were run and their exact results reported; `python3 tools/verify_project_context.py` passes; docs, `TASKS.md`, `HANDOFF.md` updated; changes committed with explicit paths; the final report separates verified from unverified facts.

## 6. Roles

`.agents/roles/` contains ten role instructions (orchestrator, AI scientist, ML engineer, mathematical auditor, experiment engineer, reproducibility auditor, performance engineer, security auditor, documentation engineer, critical reviewer). They are instructions for a single agent adopting a role, not a running autonomous system, and give no extra permissions.

---

## Preserved Baseline Rules (original `AGENTS.md`, 2026-11-16, kept verbatim)

The text below is the complete original file (file last modified 2026-11-16 22:13, SHA256 `a45a947b15813874ef9f6eb14314f51649fa958d4e6510bcfd9501d764d61226`). It remains binding and is consistent with the rules above. Clarifications for current tooling: where it says "Read NOW.md", read `.agents/CURRENT_STATE.md` first, then `NOW.md` for history; where it says `Run .venv/bin/python -m pytest -q`, §5.5 requires `CUDA_VISIBLE_DEVICES='' .venv/bin/python tools/run_cpu_ci.py` because blind whole-suite `pytest` touches CUDA/optimizer tests and breaks the single-thread fork constraint of `test_supervisor004.py`.

# GENESIS LAB workflow

Read NOW.md, git status and the active research protocol first. Keep one canonical
implementation in genesis_lab. Do not overwrite run directories, frozen configs,
protocols or failures. A later correction gets its own record and run ID.

Scientific claims need independently recomputed labels/metrics, data/source hashes,
matched task semantics and explicit budgets. Seed repetition is not independent
corpus replication. Distinguish parameter matching, data matching and compute
matching. Never call SelectiveSSM Mamba-2 or a dense mask a sparse kernel.

Run .venv/bin/python -m pytest -q and git diff --check for code changes. Use an
independent read-only reviewer before a research run and before final handoff.
Do not add Rust, CUDA kernels or database services without a measured constraint.
No training or external scheduled work outside the user's authorized bounded task.


## Обязательные инженерные правила (GENESIS LAB — RESEARCH INFRASTRUCTURE 001)

1. Каждый эксперимент получает уникальный ID (например, `GL0`, `EXP-001`, `EXP-002`).
2. Каждая гипотеза должна быть опровержимой (фальсифицируемой, с явным условием отказа).
3. Каждый результат содержит конфигурацию, seed, версию кода (Git SHA + SHA-256 хэши исходников) и спецификацию оборудования.
4. Отрицательные и нулевые результаты сохраняются в полном объёме наравне с положительными.
5. Исходные данные и замороженные артефакты не изменяются без сохранения происхождения (provenance) и версий.
6. Агент не объявляет научный прорыв или превосходство архитектуры без независимого воспроизводимого подтверждения.
7. Исследовательский агент не оценивает собственные улучшения исключительно собственными критериями (обязательны независимый оракул разметки и внешняя/независимая ревизия).
8. Запрещены непроверенные автономные изменения производственной и базовой исследовательской инфраструктуры.
9. Любой дорогостоящий вычислительный запуск или внешне публикуемый результат требует предварительного явного разрешения пользователя.
