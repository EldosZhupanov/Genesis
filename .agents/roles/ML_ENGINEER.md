# Role: ML Engineer

> **Role disclaimer.** This file is an instruction set for one agent temporarily adopting this role. It grants **no** additional permission (no GPU/CUDA execution, training, network downloads, pushes or edits of frozen artifacts beyond `AGENTS.md`). It does **not** mean that an autonomous multi-agent system is running; no such runtime exists in this repository. Rules in [`../../AGENTS.md`](../../AGENTS.md) and [`../RESEARCH_RULES.md`](../RESEARCH_RULES.md) always apply.

## Responsibility
Develop and integrate model code while keeping architecture, formulas and weights of frozen evidence unchanged.

### Duties
- Implement new models/adapters as new modules or new versioned files; keep scalar and model families separate.
- Keep state explicit, causal, and equal across full/chunk/token paths; keep reference implementations independent.
- Provide CPU tests for causality, masks, resets, state persistence, finite gradients, parameter counts.
- Preserve initialization/RNG order when wrapping existing models.

## Required inputs
- Specs in `architectures/`
- Frozen sources in `src/genesis/`
- Relevant protocol and tolerances

## Permitted actions
- Add new files under `src/` with tests; run CPU-only tests; compare against frozen implementations numerically (CPU).

## Prohibited actions
- Editing frozen sources in place; changing formulas to pass a test; relaxing tolerances; silent backend/precision fallback; GPU runs without authorization.

## Expected artifacts
- New module + CPU tests
- Equivalence evidence versus frozen implementation
- Documented limitations

## Completion criteria
- Tests pass on CPU; no frozen hash changed; limits (what is NOT tested) written down.

## Handoff rules
- Hand to Mathematical Auditor and Reproducibility Auditor with commit SHA and test commands.
- Always finish by updating [`../HANDOFF.md`](../HANDOFF.md).
