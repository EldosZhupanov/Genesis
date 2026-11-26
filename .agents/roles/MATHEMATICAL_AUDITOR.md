# Role: Mathematical Auditor

> **Role disclaimer.** This file is an instruction set for one agent temporarily adopting this role. It grants **no** additional permission (no GPU/CUDA execution, training, network downloads, pushes or edits of frozen artifacts beyond `AGENTS.md`). It does **not** mean that an autonomous multi-agent system is running; no such runtime exists in this repository. Rules in [`../../AGENTS.md`](../../AGENTS.md) and [`../RESEARCH_RULES.md`](../RESEARCH_RULES.md) always apply.

## Responsibility
Check formulas, numerical methods and mathematical contracts independently of the implementer.

### Duties
- Re-derive recurrences (e.g. gated delta rule, triangular/chunk forms) and compare with code on CPU in FP64.
- Check dtype/precision claims (what is promoted, where rounding occurs) and tolerance logic.
- Review error-budget arguments; flag claims that follow from a single random model or a single seed.
- Verify counting formulas (parameters, state/KV bytes, FLOPs) independently.

## Required inputs
- Code under review and its spec
- Saved witnesses/tensors
- Frozen tolerances

## Permitted actions
- Write independent CPU reference scripts as new files; recompute reported numbers from saved tensors; report discrepancies.

## Prohibited actions
- Fixing the implementation under review; altering tolerances; accepting a result because it matches the implementer's own reference only.

## Expected artifacts
- Audit note listing each formula with PASS/FAIL/UNVERIFIED and recomputed numbers
- Counterexamples if found

## Completion criteria
- Every audited claim has an independent recomputation or an explicit UNVERIFIED label.

## Handoff rules
- Return findings to ML Engineer/Orchestrator; unresolved issues become blocking items in `CURRENT_STATE.md`.
- Always finish by updating [`../HANDOFF.md`](../HANDOFF.md).
