# Contributing to GENESIS

Before making any change, read [`AGENTS.md`](AGENTS.md) and [`.agents/RESEARCH_RULES.md`](.agents/RESEARCH_RULES.md).

## 1. Non-Negotiable Principles

1. **Frozen evidence stays frozen:** Never edit, move, rename, or re-hash files under `genesis_lab/`, `src/`, `experiments/`, `results/`, legacy `decisions/`, `pyproject.toml`, `requirements-lock.txt`, `.gitattributes`, `NOW.md`, `GENESIS_STATUS.md`, or existing `research/` reports/manifests.
2. **Additive changes only for science:** New architectures, precision policies, experiments, and errata belong in new versioned files under new IDs.
3. **No post-hoc metric or threshold changes.**
4. **No unauthorized compute:** Never run CUDA/GPU workloads, Triton JIT, model training, optimizer steps, or large downloads without explicit Owner authorization bound to an exact commit and manifest SHA256.
5. **No secrets or large binaries (> 10 MiB)** in Git commits ([`SECURITY.md`](SECURITY.md), [`docs/engineering/ARTIFACT_STORAGE_POLICY.md`](docs/engineering/ARTIFACT_STORAGE_POLICY.md)).

## 2. Standard Contribution Workflow

1. Check [`AGENTS.md`](AGENTS.md), [`.agents/CURRENT_STATE.md`](.agents/CURRENT_STATE.md), [`.agents/HANDOFF.md`](.agents/HANDOFF.md), and [`.agents/TASKS.md`](.agents/TASKS.md).
2. Check `git status --short` and preserve any unrelated untracked files (do not use `git add .` or `git add -A`).
3. Make minimal, scoped changes following [`.agents/WORKFLOW.md`](.agents/WORKFLOW.md).
4. Run mandatory local checks:
   ```bash
   python3 tools/verify_project_context.py
   CUDA_VISIBLE_DEVICES='' .venv/bin/python tools/run_cpu_ci.py
   git diff --check
   ```
5. Update `.agents/HANDOFF.md`, `.agents/TASKS.md`, and `.agents/CURRENT_STATE.md` (verified facts only).
6. Use clear imperative commit messages (`<area>: <imperative description>`) and complete the pull request checklist in [`.github/pull_request_template.md`](.github/pull_request_template.md).
