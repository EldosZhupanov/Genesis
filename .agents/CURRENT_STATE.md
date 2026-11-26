# GENESIS — current state

**Single live source of truth.** Every line below was verified on 2026-11-26 against the repository or is attributed to a cited document. Do not add status you did not verify. Unknown = `UNKNOWN` / `NOT_RECORDED` / `NOT_TESTED`.

| Field | Value |
|---|---|
| Last updated | 2026-11-26 |
| Scientific state verified against commit | `f332d74be067959d369ddfece0ade5ae2beef3e8` (branch `research/foundation-model-precision-upstream-001`; `main` was fast-forwarded to it). Documentation/infrastructure commits on `main` after that commit do not change any scientific status. |
| Remote | `origin` = private `EldosZhupanov/Genesis` |
| Research phase | Evidence gate **G1 (systems)** — foundation Model Gate004 blocked at design stage; a CPU-only precision study (`FOUNDATION-MODEL-PRECISION-UPSTREAM-001`) is preregistered, partially executed, **unreviewed and uncommitted** |
| Last completed GPU experiment | `FOUNDATION-BF16-001/run001` (2026-11-26, one authorized run, consumed) — `research/FOUNDATION_BF16_001_RESULT.md` |
| Last committed scientific work | Preregistration commit `f332d74` (CPU precision diagnostics) — `research/experiments/FOUNDATION-MODEL-PRECISION-001/PROTOCOL.md` |

## Headline status

- **Foundation Model Gate004 (`FOUNDATION-MODEL-GATE004`): `GO_DESIGN_ONLY` / `NO-GO_PRE_RUN`.** `execution_ready=false`, `execution_authorized=false`, no claim, no command. Frozen manifest SHA256 `6659ec1302ba3a303fcb176822792ea28ed95c29966e266118b17532d14e60e7` (`experiments/FOUNDATION-MODEL-GATE004/EXECUTION_MANIFEST.json`). **No full-scale GPU run is authorized.**
- Model **A** (dense GQA Transformer) remains the mandatory baseline. Model **B** has unresolved numerical-precision blockers.
- Earlier FP32 and BF16 **primitive** GO is valid only inside the original small configuration (B1/T64/H2/K=V32/chunk64).
- CPU mock/integration results are **not** evidence of GPU correctness or performance. Language-model quality is **not established**; no foundation model has been trained.
- Owner statement of 2026-11-26 was checked against local history and matches (`docs/research/FOUNDATION_GATE004_BLOCKERS.md`); no newer committed decision exists.

## Subsystem status

| Subsystem | Status | Scope / caveat | Evidence |
|---|---|---|---|
| GL0 bench | PASS (technical); architecture effect INCONCLUSIVE | 12 tiny runs | `research/GL0_RESULT.md` |
| EXP-001 MQAR pilot | COMPLETE; negative (no advantage; 0/38 overwritten keys) | one seed | `experiments/EXP-001/RESULT.md` |
| EXP-002 baseline learning | Narrow qualification PASS; all-strata gate FAIL | final test consumed | `experiments/EXP-002/RESULT.md` |
| EXP-003 topology design | `GO_DESIGN_ONLY` | design only | `research/Q1_DESIGN_AUDIT.md` |
| EXP-003 Q1 learning pilot | COMPLETE; effect INCONCLUSIVE; scaling NO-GO | one trained pair | `research/Q1_LEARNING_PILOT.md` |
| Prior-art audit | COMPLETE; no `POTENTIALLY_NEW` claim | access limits recorded | `research/PRIOR_ART_AUDIT.md` |
| Foundation selection | B target / A baseline / C deferred — engineering direction only | analytical estimates | `research/FOUNDATION_DECISION.md` |
| CUDA diagnostic 002 | COMPLETE; old 5120 MiB intake minimum missed by 48 MiB in 3/3 | cause unresolved | `research/FOUNDATION_CUDA_DIAGNOSTIC_002.md` |
| Kernel 003 (+A001/A002) | CONSTRAINT_BLOCKED → PARTIAL → PARTIAL (FP32 forward matrices PASS in A002) | consumed | `research/FOUNDATION_KERNEL_GATE_003_A002.md` |
| FP32 backward 001/002/003 | PARTIAL each (observation deadline / logger bug / JIT deadline) | consumed | `research/FOUNDATION_FP32_BACKWARD_003.md` |
| FP32 backward 005 | PASS (small primitive) | consumed | `research/FOUNDATION_FP32_BACKWARD_005.md` |
| BF16-001 | PASS (small primitive); `OVERALL_PRIMITIVE_GATE = GO` within that scope | consumed | `research/FOUNDATION_BF16_001_RESULT.md` |
| A/B CPU reference implementations | PASS small-model CPU tests; scale-S A short checks PASS; **scale-S B full/token FP32 FAIL** (36/294,912 elements outside atol 2e-5/rtol 2e-4; max abs 3.7550926e-5) | CPU only | `research/FOUNDATION_MODEL_GATE004_PREPARATION.md` |
| Gate004 | `GO_DESIGN_ONLY` / `NO-GO_PRE_RUN` | no GPU authorization | `research/FOUNDATION_MODEL_GATE004_NEXT_STEPS.md` |
| Precision study 001 | PREREGISTERED; exploratory stage executed, **uncommitted**; confirmation stage not executed; not independently reviewed | see below | `research/experiments/FOUNDATION-MODEL-PRECISION-001/CONFIG.json` |
| Repository infrastructure | Initialized 2026-11-26 (this task): registries, agent context, verifier, CPU CI | self-audit only | `docs/audit/INITIAL_REPOSITORY_AUDIT.md` |

## Latest confirmed numerical facts (CPU, Gate004 preparation)

- Scale-S CPU BF16 calibration on identical quantized weights (no optimizer): logits relative-L2 A 0.01003715732, B 0.08744245242; largest selected gradient relative-L2 A 0.01728308001, B 0.34456367717. Draft research targets (0.05 logits, 0.15 gradients) are **exceeded by B**; those targets are not accepted GPU tolerances (`research/FOUNDATION_MODEL_GATE004_PREPARATION.md`).
- Independent reviewer reproduced the B FP32 failure in the original frozen `FoundationLM` (same weight SHA256 `f850d2c9…`); FP64-tensor path reduces max abs to 1.1013538e-7. Consistent with finite-precision accumulation; **exact source not isolated**; tolerance was not widened.

## Uncommitted preceding work (preserved, not interpreted)

140 untracked files from an earlier agent: `tools/fetch_precision_registry001.py`, `tools/fetch_precision_upstream001.py`, and 138 files under `results/foundation_model_precision_audit_001/` (exploratory run001, FP32 trace ledger, upstream downloads, selection files; note that `results/foundation_model_precision_audit_001/tests/{test_precision001.py,UNIT_001.log}` ARE committed at `f332d74`). Backed up outside the repository with SHA256 (`/home/eldos/genesis_lab_backups/pre_init_2026-11-26_f332d74/`). Observations read from those files only: exploratory best selected policy P8 score 1.3425682504836716 (targets not met), selection recorded before confirmation, a recorded protocol deviation (overlapping trace and exploratory parents), confirmation not run. Status: **UNREVIEWED / INCOMPLETE**. They are not committed in this repository state. See `GEN-003`.

## Known issues

1. `NOW.md`, `GENESIS_STATUS.md`, `research/research_log.md` are stacked historical text; several historical hash manifests no longer match them by design (`docs/audit/INITIAL_REPOSITORY_AUDIT.md` §6).
2. `research/hypotheses/HYP-001-gated-delta-hybrid.md` and `research/sources/VERIFICATION_REGISTRY.md` carry superseded labels (corrected in `research/audit_001.md` and `research/hypotheses/REGISTRY.md`).
3. Gate004 supervisor tests must run in a fresh single-threaded process; running them after PyTorch tests in one `pytest` process fails 5 tests. `tools/run_cpu_ci.py` handles this. Historical broad-suite failures are preserved in reports.
4. Several reports are Russian-language.
5. No license file exists (owner decision, `GEN-009`).

## Blocking problems for Gate004 execution

1. Scale-S B FP32 full-vs-token discrepancy under the initial criterion is unexplained to a root cause.
2. CPU BF16 model error budget for B is unresolved (exceeds draft targets).
3. JIT/autotune counts for new H8/K64/V64/None-state/length specializations have no justified upper bound; proposed 2 GiB / 2400 s is not certified.
4. GPU-capable full-model campaign runtime and witness reconciliation are not execution-qualified.
5. No source-bound independent `PASS_PRE_RUN` and no owner authorization.

## Open tasks

See [`TASKS.md`](TASKS.md). Active: `GEN-003`.

## Permitted next actions (without further authorization)

- CPU-only review, freezing and (under the existing preregistered protocol's CPU budgets and rules) completion of `FOUNDATION-MODEL-PRECISION-UPSTREAM-001`, with a new independent review, keeping all failures.
- CPU-only design of a revised model error/resource contract as a **new** protocol.
- Documentation, registry, tooling and test-infrastructure work that does not touch frozen files.
- Additive errata for stale documents.

## Prohibited actions (without a new explicit, source-bound owner authorization)

GPU/CUDA/Triton-JIT execution; Gate004 campaign; full-model optimizer/training; extra seeds; cloud/paid services; model or data downloads; replaying consumed claims (A001, A002, 001–003, 005, BF16-001); relaxing any tolerance; editing frozen artifacts; pushing unreviewed workspaces; choosing a license; Git history rewrite.

## Evidence pointers

- Registries: `research/hypotheses/REGISTRY.md`, `research/EXPERIMENTS_REGISTRY.md`, `research/SCIENTIFIC_CLAIMS_REGISTRY.md`
- Gate004: `experiments/FOUNDATION-MODEL-GATE004/PROTOCOL.md`, `experiments/FOUNDATION-MODEL-GATE004/PRE_RUN_REVIEW.json`, `docs/research/FOUNDATION_GATE004_BLOCKERS.md`
- Audit: `docs/audit/INITIAL_REPOSITORY_AUDIT.md`, `docs/audit/PROTECTED_FILES_INVENTORY.json`
- History: `research/research_log.md`, `research/RESEARCH_LOG_INDEX.md`, `NOW.md`
