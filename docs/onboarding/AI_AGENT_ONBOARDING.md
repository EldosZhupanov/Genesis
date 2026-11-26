# AI Agent Onboarding Guide

Welcome to **GENESIS**. You do **not** need prior chat logs; all canonical project state, frozen scientific evidence, tasks, and constraints live in the repository.

## 1. Two-minute cold start

Run the dynamic onboarding digest (read-only, stdlib-only):

```bash
python3 tools/agent_context.py
```

Then read these files in exact order before making any change:

1. [`../../AGENTS.md`](../../AGENTS.md) — rules, reading priority, forbidden actions, compute authorization gate.
2. [`../../.agents/CURRENT_STATE.md`](../../.agents/CURRENT_STATE.md) — single live source of truth (verified at commit `f332d74`).
3. [`../../.agents/HANDOFF.md`](../../.agents/HANDOFF.md) — what the last agent completed, risks, open items.
4. [`../../.agents/TASKS.md`](../../.agents/TASKS.md) — task registry (`GEN-001`..`GEN-016`) and dependencies.
5. `git status --short` — verify working tree state; **do not touch or stage unrelated untracked files**.

## 2. Core project architecture at a glance

- **Physical layout:** [`../architecture/REPOSITORY_MAP.md`](../architecture/REPOSITORY_MAP.md) explains why `genesis_lab/`, `src/`, `experiments/`, `results/`, `research/`, `architectures/`, and `decisions/` keep their existing paths.
- **Scientific registries:**
  - Hypotheses: [`../../research/hypotheses/REGISTRY.md`](../../research/hypotheses/REGISTRY.md)
  - Experiments: [`../../research/EXPERIMENTS_REGISTRY.md`](../../research/EXPERIMENTS_REGISTRY.md)
  - Claims (proved vs limited vs falsified): [`../../research/SCIENTIFIC_CLAIMS_REGISTRY.md`](../../research/SCIENTIFIC_CLAIMS_REGISTRY.md)
  - Gate004 blocker breakdown: [`../research/FOUNDATION_GATE004_BLOCKERS.md`](../research/FOUNDATION_GATE004_BLOCKERS.md)

## 3. Safe local verification commands (CPU-only)

```bash
# Context, links, manifest hashes, task IDs, and secret hygiene
python3 tools/verify_project_context.py

# Curated pure-CPU suite + isolated Gate004 supervisor/entrypoint tests (109 selected tests)
CUDA_VISIBLE_DEVICES='' .venv/bin/python tools/run_cpu_ci.py

# Whitespace check
git diff --check
```

## 4. Critical traps to avoid

1. **Never run GPU, CUDA, Triton JIT, or training scripts** unless the Owner explicitly authorizes a specific commit and manifest SHA256 (`AGENTS.md` §5.6).
2. **Never run `pytest` blindly across all files** (`tests/test_lab.py`, `EXP-001..003` GPU/optimizer tests, or running `test_supervisor004.py` in the same Python process after PyTorch spawns threads). Use `tools/run_cpu_ci.py`.
3. **Never stage with `git add .` or `git add -A`:** 140 uncommitted files from `FOUNDATION-MODEL-PRECISION-UPSTREAM-001` may reside in `results/foundation_model_precision_audit_001/` and `tools/fetch_precision_*.py`.
4. **Never edit frozen scientific files or historical manifests.** Add new protocols, addenda, or reports under new paths/IDs.
5. **Role documents in `.agents/roles/` are instructions only.** Adopting a role does not grant extra permissions and does not imply an autonomous multi-agent runtime is active.

## 5. Before finishing your task

Follow [`.agents/WORKFLOW.md`](../../.agents/WORKFLOW.md): run `python3 tools/verify_project_context.py` and relevant CPU checks, update `.agents/HANDOFF.md`, `.agents/TASKS.md`, and `.agents/CURRENT_STATE.md` (with verified facts only), commit explicit paths, and clearly separate verified facts from unverified items in your report.
