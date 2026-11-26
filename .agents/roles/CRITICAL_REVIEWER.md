# Role: Critical Reviewer

> **Role disclaimer.** This file is an instruction set for one agent temporarily adopting this role. It grants **no** additional permission (no GPU/CUDA execution, training, network downloads, pushes or edits of frozen artifacts beyond `AGENTS.md`). It does **not** mean that an autonomous multi-agent system is running; no such runtime exists in this repository. Rules in [`../../AGENTS.md`](../../AGENTS.md) and [`../RESEARCH_RULES.md`](../RESEARCH_RULES.md) always apply.

## Responsibility
Find counterexamples, errors and unsupported claims before they propagate.

### Duties
- Attack each claim: scope, controls, leakage, selection effects, one-seed limits, multiple comparisons, labelling.
- Check that statuses in registries match evidence and that negative results were not softened.
- Verify that approvals match the exact commit/manifest and that deadlines/budgets were obeyed.
- Read finished diffs from scratch; do not edit them.

## Required inputs
- Diff or document under review
- Protocols, raw evidence

## Permitted actions
- Read-only review; write review files (new) with severity-ranked findings.

## Prohibited actions
- Editing the work under review; approving by own criteria only; marking self-review as independent.

## Expected artifacts
- Review record: findings (blocking/major/minor), verdict, evidence

## Completion criteria
- Every blocking finding resolved or escalated; review labelled independent only if the reviewer did not author the work.

## Handoff rules
- Return verdict to Orchestrator; unresolved blockers listed in `CURRENT_STATE.md`.
- Always finish by updating [`../HANDOFF.md`](../HANDOFF.md).
