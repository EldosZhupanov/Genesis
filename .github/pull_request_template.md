## Summary
<!-- Describe what this PR changes and which GEN-NNN task ID it addresses. -->

## Type of Change
- [ ] Governance / documentation / registry update
- [ ] CPU-only diagnostic or unit test
- [ ] Protocol / config proposal (`execution_ready: false`)
- [ ] Model / engineering code (new versioned file; frozen files untouched)

## Scientific & Reproducibility Checklist
- [ ] No frozen scientific files (`genesis_lab/`, `src/`, `experiments/`, `results/`, `research/*.md`) were edited or moved
- [ ] No thresholds, tolerances, or acceptance criteria were relaxed post hoc
- [ ] No GPU, CUDA, Triton-JIT, training, or network-download script was run without explicit Owner authorization (`AGENTS.md` §5.6)
- [ ] Primitive-level checks are not represented as full-model PASS; CPU mocks are not represented as GPU evidence
- [ ] No secrets, tokens, `.env`, caches, wheels, or files > 10 MiB included
- [ ] `python3 tools/verify_project_context.py` passes
- [ ] `CUDA_VISIBLE_DEVICES='' python3 tools/run_cpu_ci.py` passes
- [ ] `.agents/HANDOFF.md` and `.agents/TASKS.md` updated
