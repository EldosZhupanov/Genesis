# Hypothesis registry

Canonical registry. It **adds** an index over, and never replaces or edits, the frozen hypothesis text in `research/hypotheses/HYP-001-gated-delta-hybrid.md` and the per-experiment protocols. Allowed statuses (only these): `PROPOSED`, `PREREGISTERED`, `UNDER_INVESTIGATION`, `SUPPORTED_WITHIN_SCOPE`, `FALSIFIED`, `INCONCLUSIVE`, `DEFERRED`. `SUPPORTED_WITHIN_SCOPE` never means "true in general". Status changes require evidence and a new dated line; do not edit the old line's evidence. Registry as of 2026-11-26 (commit `f332d74`).

### HYP-GL0 — tiny memory test bench can show architecture differences
- **Status:** INCONCLUSIVE
- Refutation/criterion: GL0 protocol was a technical qualification, no confirmatory comparison (`research/PROTOCOL.md`).
- Tested boundary: 12 runs, 128 train examples, accuracies 0–8.33% vs chance 3.125%.
- Evidence: `research/GL0_RESULT.md`, `results/gl0_smoke/hashes.json`.
- Limits: 24 predictions per cell from shared examples; dense mask; Python scan.

### HYP-SG-GDN — external SG-GDN draft is a valid runnable design
- **Status:** FALSIFIED
- Criterion/outcome: reproduced counterexamples (algebraic mismatch with canonical GDN, zero-neuron reset bug, wrong memory ratio, surprise inversion).
- Evidence: `research/HYPODIVE_TRIAGE.md`, `results/antigravity_audit_001/findings.json`.
- Limits: refers to the external draft, not to canonical GDN.

### HYP-001 — gated-delta hybrid beats GRU/Transformer on overwrite recall (H1.1, H1.2)
- **Status:** INCONCLUSIVE
- Frozen text: `research/hypotheses/HYP-001-gated-delta-hybrid.md` (header still says "PREREGISTERED / AWAITING APPROVAL" and cites the withdrawn Impossibility-Triangle theorem; those labels are superseded, see `research/audit_001.md`).
- Refutation criteria in the frozen text: GDN − GRU < 15 pp or both at chance; ablations not worse.
- Outcome: EXP-001 pilot 3/304, 1/304, 4/304, 0/304; 0/38 overwritten keys; no architecture ranking possible; models did not learn recall at that budget, so the preregistered criteria could not be meaningfully evaluated.
- Evidence: `experiments/EXP-001/RESULT.md`. Limits: one seed, 100 steps.

### HYP-002-H1/H2 — unchanged Transformer learns key-dependent recall on the bounded EXP-002 task
- **Status:** SUPPORTED_WITHIN_SCOPE
- Boundary: 4 keys / 4 values / T32 / A2–A4, one init seed (42), curriculum 1000 steps.
- Evidence: primary 256/256 and 64/64 paired query switches; `experiments/EXP-002/RESULT.md`.
- Limits: final test consumed; correlated strata; registered all-strata gate FAILED.

### HYP-002-GEN — the same Transformer learned a general latest-write-wins / unseen-binding rule
- **Status:** FALSIFIED
- Outcome: genuinely unseen bindings 0/78; overwritten key 17/64 (post-hoc descriptive partitions); all strata 900/1280.
- Evidence: `experiments/EXP-002/RESULT.md`, `results/EXP-002/run001/final_control_diagnostics.json`.
- Limits: scope = this training distribution; does not say the rule is unlearnable.

### HYP-003-Q1-DESIGN — a degree-matched, non-isomorphic support-topology contrast can be generated with balanced data
- **Status:** SUPPORTED_WITHIN_SCOPE
- Evidence: `research/Q1_DESIGN_AUDIT.md`, `experiments/EXP-003/FINAL_DESIGN_REVIEW.md`. Limits: frequencies, cycles and twins co-vary; λ2 not isolated.

### HYP-003-Q1-LEARN — topology A (complement C10) generalizes better than B (C4∪C6)
- **Status:** INCONCLUSIVE
- Outcome: common-held macro A 22.9261% vs B 32.03125% (A − B = −9.1051 pp, 95% conditional interval includes 0; model-seed interval not estimable); the directional H1 (A ≥ B + 5 pp) is unsupported.
- Evidence: `research/Q1_LEARNING_PILOT.md`. Limits: one trained pair; final consumed.

### HYP-FOUND-PRIM-FP32 — official FLA chunk-GDN FP32 forward/backward matches FP64 oracles on SM89 for B1/T64/H2/K=V32
- **Status:** SUPPORTED_WITHIN_SCOPE
- Evidence: `research/FOUNDATION_FP32_BACKWARD_005.md`. Limits: two beta regimes, two repeats; not other head sizes, None state, longer lengths, or full models.

### HYP-FOUND-PRIM-BF16 — same primitive in mixed BF16 (qkv) / FP32 (gates, h0) meets frozen tolerances
- **Status:** SUPPORTED_WITHIN_SCOPE
- Evidence: `research/FOUNDATION_BF16_001_RESULT.md`. Limits: same small configuration only; telemetry PARTIAL.

### HYP-FOUND-MODEL-B — full scale-S model B runs correctly and within a bounded budget on the RTX 4050, and is a worthwhile alternative to A
- **Status:** PROPOSED
- Gate: Gate004 (never executed). CPU facts: B full/token FP32 FAIL under the initial criterion; CPU BF16 error exceeds draft targets. GPU status NOT_TESTED. Quality/efficiency relative to A is not tested.
- Evidence: `research/FOUNDATION_MODEL_GATE004_PREPARATION.md`, `experiments/FOUNDATION-MODEL-GATE004/EXECUTION_MANIFEST.json`.

### HYP-PRECISION-001-H1 — B's full/token FP32 differences come from finite-precision shape-dependent reductions and amplification, not from state/mask/position semantics
- **Status:** UNDER_INVESTIGATION
- Falsification (preregistered): identical-input core/state inconsistency, or a persistent semantic discrepancy under FP64.
- Evidence so far: preregistration `research/experiments/FOUNDATION-MODEL-PRECISION-001/PROTOCOL.md`; earlier committed evidence: FP64-tensor path reduces max abs to 1.1e-7 (`research/FOUNDATION_MODEL_GATE004_PREPARATION.md`). New run outputs are uncommitted and unreviewed.

### HYP-PRECISION-001-H2 — explicit precision islands lower B's arithmetic error using exactly the same quantized weights
- **Status:** UNDER_INVESTIGATION
- Falsification (preregistered): no fixed candidate improves the score, confirmation fails, or the island needs unsupported kernel/state/dtype semantics.
- Evidence so far: only uncommitted exploratory outputs (best selected policy score 1.3426, targets not met, confirmation not run). No conclusion drawn here.

### HYP-FOUND-C-MOE — adding a sparse MoE to B is warranted
- **Status:** DEFERRED
- Reason: no demonstrated dense-FFN bottleneck; higher integration risk and optimizer-state cost. Evidence: `research/FOUNDATION_DECISION.md`.
