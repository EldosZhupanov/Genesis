# Current state — 2026-11-16

TASK 002 audit complete for AVAILABLE artifacts:
[research/audit_001.md](research/audit_001.md).
Full training NOT RUN. Ten prior-agent artifacts preserved byte-identical in
[manifest](research/reports/audit001_originals/manifest.json).

Critical literature correction: arXiv:2605.05066 is WITHDRAWN (2026-08-06), not a
verified theorem. Prior VERIFICATION_REGISTRY / matrix / HYP-001 statements need
the corrections in audit_001. Full three NotebookLM source documents and the
GENESIS Core-1 specification are MISSING; RPT-001 remains a placeholder.

New EXP-001 has four implemented reference models and 27 explicit-path tests.
Only its local GDN recurrence is canonical; not the full published block.
CPU-only checks in results/exp001_audit_001/checks.json confirm task/control and
ablation-budget limitations. No optimizer step or new GPU experiment was run.

Prospective design: [AMENDMENT-001](experiments/EXP-001/AUDIT_AMENDMENT_001.md),
[config](experiments/EXP-001/config_audit001.json). Three primary model families,
103k ±3% target, overwritten-query stratum, independently checked labels,
explicit total costs; exploratory 3-seed comparison only. This supersedes the
old conditions for any FUTURE execution, without altering their historical text.

Next: build and independently review the EXP-001 runner against the amendment
using tiny CPU fixtures, then freeze sources/config before any training.
No stage A/B training in current TASK 002. Only after a future authorized A
qualification succeeds may a B comparison be considered. Runtime/VRAM estimates
for this unimplemented runner remain UNKNOWN.

GL0 is separate: 12 historical CUDA smoke runs, 18 tests and 480 replayed
checkpoint predictions. See [GL0 result](research/GL0_RESULT.md) and
[frozen handoff](research/HYPODIVE_BUILDER_HANDOFF.md). The short smoke did not
establish learned memory or architecture advantage. GL0 files are unchanged.

Old SG-GDN draft remains NO-GO per [HYPODIVE_TRIAGE](research/HYPODIVE_TRIAGE.md);
this is not the newer reference EXP-001. No NotebookLM connection or notebook
modification; [intake brief](research/NOTEBOOKLM_BRIEF.md) available. No remote,
publication or recurring literature job is configured. Ising Engine untouched.
