# Scientific claims registry

Claims are grouped by the strength and scope of their evidence. **A PASS at the primitive-kernel level never counts as a PASS of a whole model, and a CPU result never counts as GPU evidence.** Agent reviews are labelled as such; none of the listed reviews is external peer review. Dated 2026-11-26 (commit `f332d74`).

## A. Mathematically verified (within stated assumptions)

| Claim | Basis | Caveat |
|---|---|---|
| The independent triangular-solve chunk form and the sequential recurrence of the gated delta rule agree in FP64 (checked to `atol 1e-10, rtol 1e-8` on the frozen fixtures) | CPU audit code `tools/audit_foundation_fp32_backward005_result.py`, run result `research/FOUNDATION_FP32_BACKWARD_005.md` | Fixtures only, not a proof for all inputs |
| For unit-norm k and 0 < α ≤ 1, β ∈ (0,2), the homogeneous transition has norm ≤ 1 | `architectures/GENESIS_FOUNDATION_SPEC.md` | Exact arithmetic; no low-precision, bounded-input or capacity guarantee |
| With n known keys and independently chosen values from V values, exact recall needs at least n·log2 V bits of state | `research/audit_001.md` §4 (replaces the withdrawn theorem) | Finite-precision information bound only |
| No connected, non-isomorphic regular balanced 3+3 pair exists in the searched class; a connected 5+5 pair exists | exhaustive CPU search, `research/Q1_DESIGN_AUDIT.md` | Holds for the stated class/scope |
| Parameter counts: A 69,744,640; B 68,693,584 (closed forms equal meta-device shapes) | `research/FOUNDATION_DECISION.md`, `tests/test_foundation_engineering.py` | Counts, not quality |

## B. Verified engineering contracts

| Contract | Evidence | Caveat |
|---|---|---|
| CPU reference A/B: full = chunked = token-by-token, causality, padding, resets, state persistence, finite gradients on small models | `architectures/GENESIS_A_IMPLEMENTATION.md`, `architectures/GENESIS_B_IMPLEMENTATION.md`; re-run 2026-11-26: `tests/test_foundation_engineering.py` 17 passed, `experiments/FOUNDATION-MODEL-GATE004/tests/test_model004.py` 10 passed | Small models only |
| No silent backend substitution; adapter rejects wrong dtype/stride/NaN outputs (CPU mock) | `experiments/FOUNDATION-MODEL-GATE004/tests/test_model004.py`, `test_entrypoint004.py` (7) | Mock ≠ GPU |
| Executed GPU campaigns ran under bounded supervisors with owned-process cleanup (`owned[]`/`cleanup_errors[]` empty) | e.g. `research/FOUNDATION_FP32_BACKWARD_005.md` | Per campaign |
| CPU replays reproduce stored predictions (GL0 480/480; EXP-001 1216/1216; EXP-002 1280/1280; EXP-003 5024 queries per arm) | respective result files | Replays reuse model code; not independent re-implementations |
| Evidence integrity: manifests recompute at HEAD for the listed sets | `docs/audit/INITIAL_REPOSITORY_AUDIT.md` §6; `python3 tools/verify_project_context.py` | Differences documented there |

## C. Experimentally confirmed (inside tested scope)

| Result | Scope | Evidence |
|---|---|---|
| GL0 instrument technically qualified | 12 tiny runs | `research/GL0_RESULT.md` |
| Unchanged Transformer answers key-dependent recall on the EXP-002 distribution (256/256; query-pairs 64/64) | 4 keys/values, T32, one seed | `experiments/EXP-002/RESULT.md` |
| In-support lookup baseline qualified for EXP-003-Q1 (1072/1072; pairs 128/128 each) | common-seen edges | `research/Q1_LEARNING_PILOT.md` |
| CUDA free memory was 5,318,377,472 B in 3/3 fresh processes (48 MiB below old minimum) | this WSL2 machine | `research/FOUNDATION_CUDA_DIAGNOSTIC_002.md` |
| FP32 chunk-GDN forward/backward and BF16 mixed chunk-GDN pass frozen tolerances vs FP64 oracles on RTX 4050 | B1/T64/H2/K=V32/chunk64, two beta regimes | `research/FOUNDATION_FP32_BACKWARD_005.md`, `research/FOUNDATION_BF16_001_RESULT.md` |

## D. Limited qualification (do not generalize)

- `OVERALL_PRIMITIVE_GATE = GO` — only the frozen small FP32/BF16 configuration.
- A002: FP32 forward matrices PASS; backward not reached (PARTIAL).
- EXP-002: narrow qualification PASS but the all-strata gate FAILED.
- Scale-S A short CPU checks PASS; tiny A/B actual-entrypoint CPU integration PASS (not scale S, not GPU).
- Gate004 design accepted as `GO_DESIGN_ONLY` — not an execution approval.

## E. Untested / open

- Model-level GPU correctness, memory and latency of A and B (Gate004: `NOT_TESTED`).
- Language-model quality of any GENESIS model; B versus A quality or efficiency; matched-compute comparisons.
- Whether precision islands reduce B's error (HYP-PRECISION-001-H2); exact source of the B FP32 discrepancy (HYP-PRECISION-001-H1).
- Topology effect of support graphs (EXP-003 INCONCLUSIVE).
- Behaviour for other head sizes (H8/K64/V64), None/zero state, other lengths, long contexts, packed documents.
- Memory-superiority of hybrids: **no claim**; EXP-001's baseline cache over-retains storage.

## F. Falsified, withdrawn, contradicted, or unsupported

| Claim | Status | Evidence |
|---|---|---|
| `arXiv:2605.05066` Impossibility Triangle used as VERIFIED | Withdrawn by its author; label contradicted | `research/audit_001.md` (L01); `research/research_log.md` entry 004 |
| ParaTTT "32×" as end-to-end training speedup | Contradicted: 32× is inner-loop trajectory at 4K; end-to-end 4.9× (340M) | `research/audit_001.md` §3 |
| SG-GDN draft formulas/design | Falsified | `research/HYPODIVE_TRIAGE.md` |
| Hybrid advantage / useful recall at EXP-001 budget | Not shown (0/38 overwritten keys) | `experiments/EXP-001/RESULT.md` |
| EXP-002 general rule (unseen bindings, latest-write) | Falsified for this model/training | `experiments/EXP-002/RESULT.md` |
| "Novel memory mechanism" claims | No claim `POTENTIALLY_NEW` | `research/PRIOR_ART_AUDIT.md` |
| 256 MiB additional-allocation cap for the kernel gate | Impossible (Triton autotune 256 MiB L2-flush buffer) | `research/FOUNDATION_KERNEL_GATE_003.md` |
| 130–170 s JIT estimate for FP32 backward | Contradicted (four WY variants 58.4/63.4/64.4/24.7 s; compiler wall 254.94 s) | `research/FOUNDATION_FP32_BACKWARD_003.md` |
| Scale-S B meets the initial FP32 full-vs-token criterion | Falsified (36 of 294,912 outside atol 2e-5/rtol 2e-4); not relaxed | `research/FOUNDATION_MODEL_GATE004_PREPARATION.md` |
| Scale-S B meets draft BF16 error targets on CPU | Not met (logits rel-L2 0.08744 > 0.05; selected b-gradient rel-L2 0.34456 > 0.15) — targets are drafts, not accepted tolerances | same |
| Gate004 can be executed on the current manifest | Refused: `execution_ready=false` | `experiments/FOUNDATION-MODEL-GATE004/EXECUTION_MANIFEST.json` |
| "13 W / 23.8 tok/s" FPGA and other vendor numbers as our measurement | Author claims, not reproduced | `research/audit_001.md` §3 |
