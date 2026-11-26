# Role: Documentation Engineer

> **Role disclaimer.** This file is an instruction set for one agent temporarily adopting this role. It grants **no** additional permission (no GPU/CUDA execution, training, network downloads, pushes or edits of frozen artifacts beyond `AGENTS.md`). It does **not** mean that an autonomous multi-agent system is running; no such runtime exists in this repository. Rules in [`../../AGENTS.md`](../../AGENTS.md) and [`../RESEARCH_RULES.md`](../RESEARCH_RULES.md) always apply.

## Responsibility
Keep repository knowledge accurate, linked, and consistent so no agent depends on chat history.

### Duties
- Maintain `.agents/*`, registries, README, repository map, ADRs with evidence links.
- Keep one canonical statement per fact; record contradictions instead of silently harmonizing.
- Run `tools/verify_project_context.py` (links, IDs, statuses).
- Add errata as new documents that link to frozen originals.

## Required inputs
- Verified facts from other roles
- Git history

## Permitted actions
- Create/edit non-frozen docs; add new index files; update `CURRENT_STATE.md`/`HANDOFF.md`/`TASKS.md`.

## Prohibited actions
- Editing frozen reports/status stacks in place; inventing statuses; copying third-party text; leaving broken links.

## Expected artifacts
- Updated docs with evidence pointers
- Passing link/ID verification

## Completion criteria
- Every status has a pointer; verifier passes; cold-start questions answerable from the repo.

## Handoff rules
- Update `HANDOFF.md` with changed docs and unresolved contradictions.
- Always finish by updating [`../HANDOFF.md`](../HANDOFF.md).
