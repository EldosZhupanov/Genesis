# Task registry

Stable IDs `GEN-NNN` (never reused). Status vocabulary: COMPLETED, ACTIVE, BLOCKED, PROPOSED, REJECTED, DEFERRED. "Owner authorization" = needs an explicit owner decision/approval before the step marked. Compute budget "none" = no GPU/cloud/training allowed.

## Completed

### GEN-001 — Repository initialization, audit and safe preservation
- Status: COMPLETED (2026-11-26). Priority: P0. Dependencies: none.
- Goal: audit existing project, preserve state, create private `EldosZhupanov/Genesis`.
- Acceptance: audit report, protected inventory, external bundle + untracked backup, verified private remote.
- Compute budget: none. Blockers: none. Owner authorization: given by the task request.
- Evidence: `docs/audit/INITIAL_REPOSITORY_AUDIT.md`, `docs/audit/PROTECTED_FILES_INVENTORY.json`.

### GEN-002 — Agent context, registries, verifier and CPU CI
- Status: COMPLETED (2026-11-26). Priority: P0. Dependencies: GEN-001.
- Goal: knowledge held in the repository: `AGENTS.md`, `.agents/`, registries, ADRs, `tools/verify_project_context.py`, `tools/agent_context.py`, `tools/run_cpu_ci.py`, GitHub Actions CI.
- Acceptance: verifier exits 0; curated CPU tests pass; cold-start audit documented (self-/subagent audit, not external).
- Compute budget: none (CPU only). Blockers: none. Owner authorization: given by the task request.
- Evidence: `tools/verify_project_context.py`, `tools/run_cpu_ci.py`, `.github/workflows/ci.yml`.

## Active

### GEN-003 — Review, freeze and finish the CPU precision study `FOUNDATION-MODEL-PRECISION-UPSTREAM-001`
- Status: ACTIVE (partially executed by an earlier agent; uncommitted). Priority: P1. Dependencies: GEN-001.
- Goal: determine whether full/token FP32 and BF16 differences of scale-S B originate in finite-precision operations (H1) and whether explicit precision islands lower error with identical quantized weights (H2).
- Acceptance criteria (from the preregistered protocol): CPU only; no new seed; selection locked before reading confirmation fixtures; confirmation17/33 evaluated once; failures retained; independent source-bound review of weight identity, ledgers, selection/confirmation, upstream scope; if targets are missed the result cannot upgrade readiness.
- Compute budget: CPU only — exploratory 1200 s, confirmation 300 s, diagnostic 300 s, ≤120 s per cell, 2 threads (`research/experiments/FOUNDATION-MODEL-PRECISION-001/CONFIG.json`). No GPU.
- Blockers: the earlier run recorded overlapping trace/exploratory stages (`results/foundation_model_precision_audit_001/CPU_STAGE_OVERLAP_OBSERVATION.json` in the untracked set); its CPU pre-run review lists three follow-ups. Needs a decision whether to freeze existing artifacts as a record (and whether to include third-party upstream copies) or to start a new run ID.
- Owner authorization: not needed for CPU-only continuation under the existing protocol; **decision requested** on committing the workspace and third-party downloads.
- Evidence: `research/experiments/FOUNDATION-MODEL-PRECISION-001/PROTOCOL.md`, `research/experiments/FOUNDATION-MODEL-PRECISION-001/AMENDMENT_001.md`, `tools/model_precision001.py`.

## Blocked

### GEN-004 — Attribute the scale-S B FP32 full/token discrepancy
- Status: BLOCKED by GEN-003. Priority: P1. Dependencies: GEN-003.
- Goal: localize amplification (projection/conv/qk-norm/state/output norm) with fixed weights/inputs; preserve the original 36-element failure.
- Acceptance: per-operation ledger reproduced independently; no tolerance change.
- Budget: CPU only. Owner authorization: none for CPU work. Evidence: `research/FOUNDATION_MODEL_GATE004_NEXT_STEPS.md`.

### GEN-005 — Revised model error contract / precision policy for B
- Status: BLOCKED by GEN-003, GEN-004. Priority: P1.
- Goal: prospective, independently reviewed error budget (logits, gradients, state) or precision policy; architecture and shapes unchanged.
- Acceptance: new protocol/amendment with new IDs; reviewed before any GPU request; draft 0.05/0.15 targets not treated as accepted.
- Budget: CPU only. Owner authorization: required to adopt a new acceptance contract. Evidence: `research/FOUNDATION_MODEL_GATE004_PREPARATION.md`.

### GEN-006 — Bounded JIT/specialization and resource contract for H8/K64/V64
- Status: BLOCKED by GEN-005. Priority: P2.
- Goal: justify an upper bound on new specializations and time/memory ceilings, or narrow the matrix.
- Acceptance: static/CPU analysis plus reviewed contract; proposed 2 GiB/2400 s remains uncertified until then.
- Budget: none for analysis. Owner authorization: required for any new budget. Evidence: `experiments/FOUNDATION-MODEL-GATE004/EXECUTION_MANIFEST.json`.

### GEN-007 — Execution-ready Gate004 GPU campaign (A then B)
- Status: BLOCKED by GEN-004, GEN-005, GEN-006. Priority: P2.
- Goal: finish runtime, actual-entrypoint CPU mock, independent source-bound `PASS_PRE_RUN`, then **request** (not take) one authorization with exact commit and manifest SHA256.
- Acceptance: all blockers in `CURRENT_STATE.md` closed or explicitly waived by the owner.
- Compute budget: **none authorized**. Owner authorization: **required**. Evidence: `experiments/FOUNDATION-MODEL-GATE004/PROTOCOL.md`.

## Proposed

### GEN-008 — Additive errata for stale frozen documents
- Status: PROPOSED. Priority: P3. Dependencies: GEN-002. Goal: errata notes linking the superseded labels in `research/hypotheses/HYP-001-gated-delta-hybrid.md` and `research/sources/VERIFICATION_REGISTRY.md` to `research/audit_001.md` (originals untouched). Budget: none. Owner authorization: none.

### GEN-009 — License decision
- Status: PROPOSED. Priority: P2. Goal: owner chooses license/terms; no file added until then. Acceptance: owner decision recorded as an ADR. Owner authorization: **required**.

### GEN-010 — Large-artifact storage decision
- Status: PROPOSED. Priority: P3. Goal: decide Git LFS/external storage before committing any artifact above the policy threshold (`docs/engineering/ARTIFACT_STORAGE_POLICY.md`). Budget: none. Owner authorization: **required** (paid storage not activated).

### GEN-011 — Language-model A/B study design (gate G2)
- Status: PROPOSED. Priority: P4. Dependencies: Gate004 resolved. Goal: protocol with licensed data, shared tokenizer, held-out evaluation, matched-compute accounting. Budget: none until approved. Owner authorization: **required**.

### GEN-012 — GitHub Project board and branch protection
- Status: PROPOSED. Priority: P3. Goal: Projects board needs `gh` token scope `project`; branch protection depends on plan; see final report for observed API responses. Owner authorization: **required** for scope change.

## Rejected / deferred

### GEN-013 — Replay of consumed GPU campaigns — REJECTED
Claims A001, A002, FP32-001/002/003/005, BF16-001 are consumed; replay would violate source-bound single-use authorization.

### GEN-014 — Relax the Gate004 FP32 criterion after observation — REJECTED
Violates "no post-hoc threshold changes" (`.agents/RESEARCH_RULES.md` §10).

### GEN-015 — C-MoE architecture work — DEFERRED
Until a demonstrated dense-FFN bottleneck (`research/FOUNDATION_DECISION.md`).

### GEN-016 — Scale beyond S / multi-billion-parameter training — DEFERRED
Local GPU cannot hold the training state; requires data, budget and gates G2–G4 (`architectures/GENESIS_FOUNDATION_SPEC.md`).
