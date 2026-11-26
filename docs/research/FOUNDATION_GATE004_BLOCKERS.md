# Foundation Model Gate004 — Status, Verification & Blockers Map (PHASE 7)

- **Document date:** 2026-11-26
- **Verified against local commits:** `ec1dc0f` (`research/foundation-model-gate004-preparation`) and `f332d74be067959d369ddfece0ade5ae2beef3e8` (`HEAD`, `main`).
- **Primary sources:** [`research/FOUNDATION_MODEL_GATE004_PREPARATION.md`](../../research/FOUNDATION_MODEL_GATE004_PREPARATION.md), [`research/FOUNDATION_MODEL_GATE004_NEXT_STEPS.md`](../../research/FOUNDATION_MODEL_GATE004_NEXT_STEPS.md), [`experiments/FOUNDATION-MODEL-GATE004/EXECUTION_MANIFEST.json`](../../experiments/FOUNDATION-MODEL-GATE004/EXECUTION_MANIFEST.json), [`experiments/FOUNDATION-MODEL-GATE004/PRE_RUN_REVIEW.json`](../../experiments/FOUNDATION-MODEL-GATE004/PRE_RUN_REVIEW.json), [`research/experiments/FOUNDATION-MODEL-PRECISION-001/PROTOCOL.md`](../../research/experiments/FOUNDATION-MODEL-PRECISION-001/PROTOCOL.md).

## 1. Verification of Owner Status Statement (2026-11-26) Against Local HEAD

| Owner Claim (2026-11-26) | Status vs Local Repository | Exact Primary Evidence |
|---|---|---|
| Gate004 status is `GO_DESIGN_ONLY / NO-GO_PRE_RUN` | **CONFIRMED** | `EXECUTION_MANIFEST.json`: `"status": "GO_DESIGN_ONLY"`, `"pre_run_status": "NO-GO_PRE_RUN"`, `"execution_ready": false`, `"execution_authorized": false`, `"proposed_command": null`; `PRE_RUN_REVIEW.json`: `"GPU_authorization": false` |
| Full-scale GPU run is NOT authorized | **CONFIRMED** | Same manifest (`"claim_created": false`); no Gate004 authorization JSON exists; `tools/foundation_model_gate004.py` has no authorized GPU campaign |
| Model A remains the mandatory baseline | **CONFIRMED** | `research/FOUNDATION_DECISION.md`, `research/FOUNDATION_MODEL_GATE004_PREPARATION.md` p.12, `NEXT_STEPS.md` p.31 |
| Earlier FP32/BF16 primitive GO holds only within initial qualification bounds | **CONFIRMED** | `FOUNDATION_BF16_001_RESULT.md` & `FOUNDATION_FP32_BACKWARD_005.md`: valid strictly for `B=1, T=64, H=2, K=V=32, chunk=64`, precomputed gates, nonzero `h0` |
| Model B has unresolved numerical precision blockers | **CONFIRMED** | Scale-S B full/token FP32 FAIL (`3.7550926e-5` max abs, `1.4856091e-5` rel-L2, 36 violations); CPU BF16 calibration B logit rel-L2 `0.08744` & `b`-grad rel-L2 `0.34456` exceed draft `0.05`/`0.15` targets |
| CPU mock ≠ GPU correctness or GPU performance; LM quality not established | **CONFIRMED** | Explicit in `FOUNDATION_MODEL_GATE004_PREPARATION.md`, `test_entrypoint004.py`, `GENESIS_A/B_IMPLEMENTATION.md` |

## 2. Post-`ec1dc0f` Chronology Check (`f332d74` & Uncommitted Workspace)

No newer authorization or decision upgrading Gate004 exists at `HEAD`. After `ec1dc0f`:
1. **Commit `f332d74` (`2026-11-26 15:31:13 +0500`):** Preregistered a **CPU-only** deterministic precision/upstream study (`FOUNDATION-MODEL-PRECISION-UPSTREAM-001`, [`PROTOCOL.md`](../../research/experiments/FOUNDATION-MODEL-PRECISION-001/PROTOCOL.md), [`AMENDMENT_001.md`](../../research/experiments/FOUNDATION-MODEL-PRECISION-001/AMENDMENT_001.md), [`CONFIG.json`](../../research/experiments/FOUNDATION-MODEL-PRECISION-001/CONFIG.json)). Explicitly states `"GPU_readiness": "NO-GO_PRE_RUN..."` and leaves Gate004 blocked manifest `6659ec1302ba3a303fcb176822792ea28ed95c29966e266118b17532d14e60e7` byte-identical.
2. **Uncommitted working-tree artifacts (140 files under `results/foundation_model_precision_audit_001/` & `tools/fetch_precision_*.py`):** Left on disk by an earlier agent (backed up externally and **not committed** to `main`). Reading those JSONs shows:
   - Exploratory run `COMPLETED` (271.78 s, CPU-only); best selected policy `P8` (`out_gate` + `residual`) achieved exploratory score `1.342568` (`exploratory_targets_met = false` vs `< 1.0`).
   - `confirmation_17` and `confirmation_33` fixtures were NOT executed (`before_confirmation = true`).
   - `CPU_STAGE_OVERLAP_OBSERVATION.json` logged overlapping trace and exploratory parent executions (a protocol stage-order deviation).
   - No post-run independent review exists yet (`GEN-003`).

## 3. Complete Technical Blocker Map

Note on blocker granularity across documents: `EXECUTION_MANIFEST.json` lists 3 high-level blockers (FP32 failure, unbounded JIT, incomplete GPU runtime), `.agents/CURRENT_STATE.md` groups them into 5 items, and the table below decomposes them into 6 distinct action items (`BLK-01..BLK-06`) separating FP32 (`BLK-01`), BF16 (`BLK-02`), JIT (`BLK-03`), memory/time ceilings (`BLK-04`), GPU runtime (`BLK-05`), and pre-run approval (`BLK-06`).

| Blocker ID | Category | Exact Quantitative / Technical Description | Primary Evidence | Resolution Track |
|---|---|---|---|---|
| **BLK-01** | FP32 Streaming Discrepancy | Full-sequence vs token-streaming Scale-S Model B (`B=1, T=9`) fails initial FP32 criterion (`atol=2e-5, rtol=2e-4`): **36 / 294,912** logits violate, max abs `3.75509262e-5`, rel-L2 `1.48560910e-5`. Independently reproduced identically in frozen `FoundationLM` (`weight_sha256: f850d2c9...`). FP64-tensor diagnostic reduces max abs to `1.10135e-7` (mixed-gate), proving sensitivity to finite precision without isolating the exact operational source. | `FOUNDATION_MODEL_GATE004_PREPARATION.md`, `MODEL_LAYOUTS_002` / `SCALE_S_B_ROUNDOFF_DIAGNOSIS_002_*` | `GEN-003` -> `GEN-004` |
| **BLK-02** | CPU BF16 Model Error Budget | Full-scale CPU BF16 calibration on identical quantized weights (`seed 40004`, no optimizer): **A** logits rel-L2 `0.010037`, max abs `0.020737`, max grad rel-L2 `0.017283`; **B** logits rel-L2 `0.087442`, max abs `0.239801`, selected `b`-gradient rel-L2 `0.344564` (exceeds draft targets `0.05` / `0.15` — which themselves are `DRAFT_NOT_ACCEPTED_FOR_EXECUTION`). Preliminary uncommitted `P8` exploratory score remains `1.3426 > 1.0`. | `FOUNDATION_MODEL_GATE004_PREPARATION.md`, `EXECUTION_MANIFEST.json`, `FOUNDATION-MODEL-PRECISION-001/CONFIG.json` | `GEN-003` -> `GEN-005` |
| **BLK-03** | Unbounded H8/K64/V64/Length JIT Counts | Primitive qualification tested only `B1/T64/H2/K=V32`. Scale-S Model B introduces `H=8, K=64, V=64`, `h0=None`, projected strided tensors `(9,1,576,9)` pre-adapter, and benchmark contexts `33/65/129/257/1025` + `B=2`. Unvisited Triton specialization + autotune count is unknown (proxy scenarios span `373 s` to `26,420 s`), making `2400 s` `NOT_JUSTIFIED`. | `COVERAGE_MATRIX.csv`, `FOUNDATION_MODEL_GATE004_PREPARATION.md` | `GEN-006` |
| **BLK-04** | Uncertified Memory & Resource Ceiling | Heuristic scenarios give peak planning allocations A `818.54 MiB` / B `1,129.15 MiB` (excluding unmeasured fragmentation). Draft `2 GiB` allocated / `1 GiB` native free / `2400 s` whole-wall contract is `"PROPOSAL_NOT_AUTHORIZED_OR_CERTIFIED"`. | `MEMORY_ESTIMATES.csv`, `EXECUTION_MANIFEST.json` | `GEN-006` |
| **BLK-05** | GPU Campaign Runtime & Telemetry Incomplete | Actual GPU-capable model campaign runtime, CUDA-first native intake, dispatch/backend recording (note: explicit masked GQA selects Math SDPA, not Flash), and full-model witness reconciliation are unbuilt/unqualified (`proposed_command: null`). | `EXECUTION_MANIFEST.json`, `PRE_RUN_REVIEW.json` | `GEN-007` |
| **BLK-06** | Missing Source-Bound Pre-Run Approval | Requires independent source-bound `PASS_PRE_RUN` on the complete executable runtime + actual-entrypoint CPU mock, followed by single-use external Owner authorization bound to manifest SHA256. | `PRE_RUN_REVIEW.json`, `AGENTS.md` §5.6 | `GEN-007` |

## 4. Permitted vs Prohibited Next Actions

- **Permitted immediately (CPU-only, no new claims):**
  1. Audit, decide disposition of, and cleanly complete `FOUNDATION-MODEL-PRECISION-UPSTREAM-001` (`GEN-003`) under its frozen CPU protocol (`CUDA_VISIBLE_DEVICES=''`, 2 threads).
  2. Complete per-operation FP32 discrepancy attribution (`GEN-004`) preserving all 36 historical violations.
  3. Draft a prospective, independently reviewable model error contract / precision policy (`GEN-005`) and narrowed/justified JIT/resource contract (`GEN-006`) under **new** experiment IDs.
- **Strictly Prohibited:**
  - Launching Gate004 GPU campaign (`EXECUTE_AFTER_APPROVAL` does not exist for Gate004; current manifest refuses execution).
  - Running Triton JIT, CUDA kernels, FLA execution, model training, optimizer steps, or additional random seeds without a new explicit Owner authorization bound to an exact commit & manifest SHA256.
  - Relaxing the initial `atol=2e-5, rtol=2e-4` FP32 criterion or promoting draft `0.05`/`0.15` BF16 targets as certified tolerances.
  - Claiming Model B quality, speed, or memory superiority over Model A.
