# GENESIS — Initial Repository Audit (PHASE 0)

- **Audit date:** 2026-11-26
- **Audited tree:** `/home/eldos/genesis_lab`, branch `research/foundation-model-precision-upstream-001`, HEAD `f332d74be067959d369ddfece0ade5ae2beef3e8` (before any change by this task).
- **Method:** read-only inventory (file listing, `git` queries, hashing, targeted reading of primary documents, CPU-only `pytest` runs). No GPU, no training, no network fetch of research data, no dependency changes.
- **Status labels:** *VERIFIED* = confirmed by a command run in this audit; *DOCUMENTED* = stated by a primary project document (path given) and not re-measured here; *UNKNOWN* = not established.
- **Auditor:** an AI agent (self-audit). It is not an independent human or external review.

All numbers below are copied from the cited primary documents or were produced by the commands named in this report.

## 1. Repository facts (VERIFIED)

| Item | Value |
|---|---|
| Git top level | `/home/eldos/genesis_lab` (single `.git`; no nested repositories found with `find -maxdepth 4 -name .git`) |
| Commits (all refs) | 74, strictly linear, first `828b3d3`, last `f332d74` |
| Local branches | `main` (`ed89fac`) and 20 `research/*` branches; every branch is an ancestor of `f332d74` (`git merge-base --is-ancestor`) |
| Tags | none |
| Remotes | none (README of 2026-11-17 states "Удалённый Git-репозиторий … не создавались") |
| Tracked files | 1877 (≈204.7 MiB: 466 `.pt` = 163 MiB, 558 `.json`, 131 `.md`, 115 `.py`) |
| Untracked files | 140 (66.2 MiB) — see §8 |
| `.git` size | 164 MiB; largest blob 12.63 MiB (`results/EXP-003/learning_001/{arm_0,arm_1,qualification}.pt`) |
| Commit authors | `Eldos <a1a1guknara@gmail.com>`, `GENESIS Research Agent <genesis-agent@localhost>` |
| Environment | Python 3.12.13, `torch==2.13.0+cu130`, `triton==3.7.1`, `numpy==2.5.4`, `pytest==9.1.1`, `networkx==3.6.1` (`pyproject.toml`, `requirements-lock.txt`, `infrastructure/ENVIRONMENT.md`) |
| Hardware (DOCUMENTED) | WSL2 Linux 6.6.114.1; NVIDIA GeForce RTX 4050 Laptop GPU, 6141 MiB, SM89, driver 591.62, CUDA 13.0; 4 logical CPUs |

Branch heads at audit time (also saved in the external backup `refs_heads.txt`):

`main` ed89fac · `research/exp-001-memory` 69e1f8e · `research/exp-002-baseline-learning` 068c33f · `research/prior-art-novelty-audit` 4b3e1da · `research/exp-003-topology-design` c85c194 · `research/exp-003-q1-learning-pilot` b9ffc32 · `research/foundation-architecture-selection` 6b41653 · `research/foundation-engineering-gate-001` 4cee8e4 · `research/foundation-cuda-diagnostic-002` 134e74e · `research/foundation-kernel-gate-003` 734490c · `…-003-a001` d0fabef · `…-003-a002` 147f91f · `research/foundation-kernel-missing-stages-001` bfb6280 · `research/foundation-fp32-backward-001` 0dace35 · `…-002` f029594 · `…-003` 5e3f11a · `research/fp32-backward-jit-cache-audit-004` cba6999 · `research/foundation-fp32-backward-005-preparation` afdbb7e · `research/foundation-bf16-001-preparation` 8bc3367 · `research/foundation-model-gate004-preparation` ec1dc0f · `research/foundation-model-precision-upstream-001` f332d74.

## 2. Directory inventory (VERIFIED)

| Path | Content |
|---|---|
| `genesis_lab/` | GL0 package: `data.py`, `models.py` (Transformer, GRU, SelectiveSSM, HGM), `run.py`, `analyze.py` |
| `src/genesis/` | Later generations: `exp001_models.py`, `memory_models.py` (+ `transformer.py`, `delta_memory.py`, `gated_delta.py`, `hybrid.py`, `data_mqar.py`, `memory_experiment.py`, `experiment_metrics.py`), `baseline_learning.py`, `baseline_tasks.py`, `foundation.py`, `foundation_gdn.py`, `foundation_model004.py` |
| `src/benchmarks/` | `associative_recall.py` (overwrite-recall generator and oracle) |
| `experiments/` | Frozen protocols/configs/reviews: `EXP-001..003`, 10 `FOUNDATION-*` directories, `templates/` |
| `results/` | Raw outputs, checkpoints, manifests, per-experiment evidence (19 directories) |
| `research/` | Reports, protocols, literature, `research_log.md`, `hypotheses/HYP-001-…`, `sources/VERIFICATION_REGISTRY.md`, `foundation_sources/`, `experiments/FOUNDATION-MODEL-PRECISION-001/` |
| `architectures/` | Specifications: `GENESIS_FOUNDATION_SPEC.md`, `GENESIS_A_IMPLEMENTATION.md`, `GENESIS_B_IMPLEMENTATION.md`, family READMEs |
| `decisions/` | `DEC-001`, `DEC-002` |
| `tools/` | 49 tracked audit/gate/harness scripts (+2 untracked fetchers, §8) |
| `tests/` | 24 test modules at top level plus tests inside `experiments/` and `results/` |
| `configs/`, `scripts/`, `infrastructure/` | GL0 configs, EXP-002 control script, environment note |
| `NOW.md`, `GENESIS_STATUS.md` | Live-status text files (stacked, "previous state retained verbatim") |

## 3. Answers to the ten required questions

### 3.1 What is GENESIS?

A single-owner research laboratory that began (2026-11-16) as a small associative-memory test bench (GL0) and, after a prior-art audit, moved (2026-11-17) to selecting and qualifying a foundation-model architecture. Owner direction (DOCUMENTED, `research/GENESIS_STRATEGIC_DIRECTION_001.md`, 2026-11-19) names three layers: *GENESIS Core* (trainable model), *Training Factory*, *Intelligence System*. Only a part of the Core layer's systems qualification (gate G1) has been worked on. No trained foundation model exists.

### 3.2 Scientific objective

Build a reproducible technology for developing strong AI measured by capability, reliability and quality per unit compute, not by number of novel modules. Present concrete target (DOCUMENTED, `research/FOUNDATION_DECISION.md`): qualify architecture **B** (3 Gated-DeltaNet blocks : 1 global-GQA block, dense SwiGLU) against the mandatory baseline **A** (dense GQA Transformer); **C** (B + MoE) deferred. This is an engineering direction, "not a demonstrated quality/performance winner".

### 3.3 Implemented architectures (separate generations; names are similar, code is not shared)

| Generation | Code | Models | Notes |
|---|---|---|---|
| GL0 | `genesis_lab/models.py` | Transformer, GRU, SelectiveSSM (explicitly *not* Mamba-2), HGM (local attention + GRU + sigmoid gate) | ≈19–22K parameters; dense mask, Python scan |
| EXP-001 draft | `src/genesis/exp001_models.py` | CausalTransformer, GRU, GatedDeltaNet, HybridTransformerGDN | `DEC-001`; single-query overwrite recall |
| EXP-001 pilot / MQAR | `src/genesis/memory_models.py` (+ components) | Transformer, DeltaNet, Gated DeltaNet, Hybrid, ≈1.10M parameters each | `DEC-002`; sequential PyTorch reference scans |
| Foundation A/B (scale S) | `src/genesis/foundation.py`, `foundation_gdn.py` | A: 69,744,640 parameters; B: 68,693,584 parameters (d512, 12 layers, vocab 32768) | Canonical GDN recurrence, CPU reference and FLA adapter |
| Gate004 integration | `src/genesis/foundation_model004.py` | `Model004` with explicit operator adapter | Same weights/architecture as above; preparation only |
| Precision-study variants | `tools/model_precision001.py` (committed at `f332d74`) | Precision "islands" P0–P8 over fixed quantized weights | CPU-only diagnostic policies, not new architectures |

Canonical Gated-DeltaNet recurrence used in the foundation code (DOCUMENTED, `architectures/GENESIS_FOUNDATION_SPEC.md`): `S_t = α_t S_{t−1} + β_t (v_t − α_t S_{t−1} k_t) k_tᵀ`, `o_t = S_t q_t`, `α = exp(−exp(A_log)·softplus(a + dt_bias))`, `β = 2·sigmoid(b)` (declared negative-eigenvalue extension, β ∈ (0,2)); state stored key-by-value.

### 3.4 What has been established experimentally (scope-limited)

| Result | Scope | Evidence |
|---|---|---|
| GL0 instrument qualified; memory hypothesis **not** evaluated adequately | 12 runs, 18 tests, accuracies 0–8.33% vs chance 3.125% | `research/GL0_RESULT.md` |
| Transformer learns key-dependent recall on a narrow distribution | EXP-002: primary 256/256, query-pair 64/64, tiny 16/16; one seed | `experiments/EXP-002/RESULT.md` |
| Graph/data design for support-topology contrast is feasible (`GO_DESIGN_ONLY`) | EXP-003 design | `research/Q1_DESIGN_AUDIT.md` |
| Baseline in-support lookup qualifies; topology effect inconclusive | EXP-003-Q1: ID 1072/1072; A−B = −9.1051 pp, 95% conditional interval includes 0 | `research/Q1_LEARNING_PILOT.md` |
| CUDA free-memory readiness failure reproduced 3/3 | 5,318,377,472 B CUDA free vs 5120 MiB minimum | `research/FOUNDATION_CUDA_DIAGNOSTIC_002.md` |
| FP32 chunk-GDN primitive forward/backward PASS | B1/T64/H2/K=V32, RTX 4050, one run | `research/FOUNDATION_FP32_BACKWARD_005.md` |
| BF16 chunk-GDN primitive PASS; `OVERALL_PRIMITIVE_GATE = GO` **only** within that small configuration | same shape, mixed qkv BF16 / gates+h0 FP32 | `research/FOUNDATION_BF16_001_RESULT.md` |
| A and B CPU reference implementations exist and pass small-model CPU tests | 17 + 10 tests re-run here, all pass | `architectures/GENESIS_*_IMPLEMENTATION.md` |

### 3.5 What was refuted, withdrawn, or contradicted

- `SG-GDN` draft: algebraic mismatch with canonical GDN, zero-neuron reset bug, wrong memory ratio → NO-GO (`research/HYPODIVE_TRIAGE.md`).
- `arXiv:2605.05066` (Impossibility Triangle): author-withdrawn; earlier "VERIFIED" label corrected (`research/audit_001.md` L01, `research/research_log.md` entry 004).
- ParaTTT "32×" applies only to the inner-loop trajectory at 4K, not end-to-end (end-to-end 4.9×) (`research/audit_001.md` §3).
- EXP-001 pilot: no architecture advantage; 0/38 overwritten-key answers correct for all four models (`experiments/EXP-001/RESULT.md`).
- EXP-002: general rule not learned — 0/78 genuinely unseen bindings, 17/64 overwritten keys; registered all-strata gate FAIL (`experiments/EXP-002/RESULT.md`).
- Prior-art audit: no claim received `POTENTIALLY_NEW` (`research/PRIOR_ART_AUDIT.md`).
- KERNEL-003: proposed 256 MiB additional-allocation cap statically impossible (Triton 256 MiB L2-flush buffer) (`research/FOUNDATION_KERNEL_GATE_003.md`).
- FP32-BACKWARD-003: estimate of 130–170 s JIT contradicted (four WY backward variants 58.4/63.4/64.4/24.7 s) (`research/FOUNDATION_FP32_BACKWARD_003.md`).
- Gate004 scale-S B: FP32 full-vs-token comparison fails the initial criterion (36 of 294,912 logits outside atol 2e-5/rtol 2e-4; max abs 3.7550926e-5; relative L2 1.4856091e-5), reproduced in the original frozen model (`research/FOUNDATION_MODEL_GATE004_PREPARATION.md`). The criterion was not relaxed.

### 3.6 Open hypotheses

EXP-003 topology effect (INCONCLUSIVE); full-model B-vs-A correctness/performance on GPU (NOT_TESTED); language-model quality of A or B (NOT_TESTED); precision-study H1/H2 (preregistered at `f332d74`, results unfinished — §8); C-MoE (deferred).

### 3.7 Frozen components

Everything under `experiments/`, `results/` (committed part), `src/`, `genesis_lab/`, `tests/`, `architectures/`, `configs/`, `decisions/`, existing `tools/` and `research/` files is treated as immutable evidence. Consumed GPU claims (A001, A002, 001–003, 005, BF16001) are never to be re-run. Verified manifest status is in §6.

### 3.8 Technical constraints

6141 MiB VRAM (M-scale training scenario already exceeds it); WSL2 CUDA free-memory 768 MiB paired gap unexplained; Triton autotune 256 MiB L2-flush; unbounded JIT counts for new H8/K64/V64/None-state/length specializations; CPU mock ≠ GPU evidence; sequential Python scans are correctness references, not performance evidence; one-seed experiments; EXP-002 final test consumed.

### 3.9 Current state at the audited HEAD

Gate004 (`FOUNDATION-MODEL-GATE004`, commit `ec1dc0f`): **GO_DESIGN_ONLY / NO-GO_PRE_RUN**, `execution_ready=false`, `execution_authorized=false`, manifest SHA256 `6659ec1302ba3a303fcb176822792ea28ed95c29966e266118b17532d14e60e7` (the recorded `EXECUTION_MANIFEST.json` was verified by reading; its self-hash was not recomputed in this audit). Newer HEAD `f332d74` adds only a preregistered CPU precision study. The owner-supplied state of 2026-11-26 matches `NOW.md` and the Gate004 reports; no newer decision granting GPU execution exists (§7).

### 3.10 Permitted and prohibited next actions

Permitted (CPU-only, no new claims): finish and independently review `FOUNDATION-MODEL-PRECISION-UPSTREAM-001`; design a revised model error/resource contract; documentation and infrastructure work. Prohibited without a new owner authorization bound to an exact manifest: any GPU/JIT/CUDA run, Gate004 campaign, training/optimizer, extra seeds, cloud, push of unreviewed work, edits to frozen artifacts, tolerance relaxation. See `.agents/CURRENT_STATE.md`.

## 4. Tests (VERIFIED in this audit; CPU only, `CUDA_VISIBLE_DEVICES=''`)

`pytest --collect-only` reports 320 tests in the configured `testpaths`. Files that reference CUDA, optimizers or subprocess machinery were **not** run blindly. These files were run individually:

| File | Result |
|---|---|
| `tests/test_foundation_costs.py` | 4 passed |
| `tests/test_foundation_engineering.py` | 17 passed |
| `tests/test_foundation_gate_analysis.py` | 2 passed |
| `tests/test_foundation_fp32_jit004.py` | 6 passed |
| `tests/test_foundation_fp32_backward005_result_audit.py` | 8 passed |
| `tests/test_bf16_result_validation.py` | 8 passed |
| `experiments/EXP-001/test_exp001_minimal.py` | 9 passed |
| `experiments/EXP-003/tests/test_graph_design.py` | 16 passed |
| `experiments/EXP-003/tests/test_learning_audit.py` | 1 passed |
| `experiments/FOUNDATION-MODEL-GATE004/tests/test_model004.py` | 10 passed |
| `experiments/FOUNDATION-MODEL-GATE004/tests/test_supervisor004.py` | 5 passed alone; **5 failed** when run after PyTorch tests in the same process |
| `experiments/FOUNDATION-MODEL-GATE004/tests/test_entrypoint004.py` | 7 passed |
| `results/foundation_model_precision_audit_001/tests/test_precision001.py` | 17 passed |

Finding: the supervisor tests require a fresh single-threaded parent process (documented in `NOW.md` for the 003 supervisor: "requires one native parent thread before timer/fork"). A combined invocation fails for that reason; the failures were not "fixed" and no test was edited. Tests that reference CUDA/optimizers (`tests/test_lab.py`, `experiments/EXP-001/tests/test_memory.py`, `experiments/EXP-002/tests/test_baseline.py`, `experiments/EXP-003/tests/test_learning_pilot.py`, many `tests/test_foundation_*supervisor*/worker*`) were intentionally **not run**. Historical documents record additional broad-suite failures (e.g. nine phase/import FAILs) that are preserved.

## 5. Security audit summary (VERIFIED; details in `docs/audit/SECURITY_AUDIT_2026-11-26.md`)

0 `.env`/key files; 0 token/key pattern matches in tracked files and in all 74 commits' patches (text files); largest blob 12.63 MiB; local absolute paths and an owner e-mail in commit metadata exist and are inherent to history (not rewritten).

## 6. Manifest integrity at HEAD `f332d74` (VERIFIED, working tree vs recorded SHA256)

PASS (all listed entries match): `EXP-002/PROTECTED.json` (70), `EXP-003/PROTECTED.json` (197), `EXP-003/PILOT_PROTECTED.json` (305), `FOUNDATION-BF16-001` `SOURCE_SHA256` (343), `PRESERVED_FILES` (1552), `CPU_EVIDENCE_SHA256` (97), `FOUNDATION-FP32-BACKWARD-005` `SOURCE_SHA256` (325) and `PRESERVED_FILES` (1356), `FOUNDATION-MODEL-GATE004` `SOURCE_SHA256` (359) and `CPU_EVIDENCE_SHA256` (93), precision-study `SOURCE_SHA256` (11), `results/foundation_model_precision_audit_001/HISTORICAL_SHA256.json` (1864), `results/gl0_smoke/hashes.json` (26), all `RAW_SHA256.json` files checked, and others.

Recorded differences (not errors of the scientific data; each preserved as found):

1. `GENESIS_STATUS.md`, `NOW.md`, `research/research_log.md` differ from the hashes in `HISTORICAL_SHA256.json`, `POST_RUN_SHA256.json`, `DERIVED_SHA256.json`, `FINAL_HANDOFF_SHA256.json`, `FINAL_SHA256.json` — these are the append-only live-status files, edited by design after each stage.
2. `tools/foundation_kernel003_a002.py`, `tests/test_foundation_kernel003_a002.py` differ from `FOUNDATION-KERNEL-003/amendments/A002/SOURCE_SHA256.json`; `SOURCE_SHA256_R001.json` (the reviewed revision) matches all 56 entries.
3. `results/EXP-003/learning_001/MANIFEST.json` lists `README.md`; the root `README.md` has since changed (the earlier hash refers to an older README revision).
4. Manifests that reference files outside the repository or that were deleted (`results/antigravity_audit_001/source_hashes.json` → 4 external drafts; cache manifests `PRESERVED_PRIVATE_002.json`, `POST_CACHE_SHA256.json` ×2 → files under `/home/eldos/.cache/genesis/…` addressed by relative names) cannot be checked from the repository alone.

Consequence for this task: `AGENTS.md`, `README.md`, `.gitignore` appear in several historical manifests (e.g. `FOUNDATION-FP32-BACKWARD-005/PRESERVED_FILES.json`; `AGENTS.md` also in four `SOURCE_SHA256.json`). The task owner explicitly requires editing `AGENTS.md` and `README.md` (and `.gitignore` hygiene). Their original bytes remain retrievable from Git at the freeze commits, and their SHA256 (before change) are recorded in `docs/audit/PROTECTED_FILES_INVENTORY.json` (`AGENTS.md` a45a947b…, `README.md` d776d898…, `.gitignore` e00f25d4…). The verifier added by this task checks those freeze-commit bytes, not the mutated working-tree bytes. No other tracked file is modified.

## 7. Gate004 status check against the local history

| Owner statement (2026-11-26) | Verification |
|---|---|
| Gate004 is `GO_DESIGN_ONLY / NO-GO_PRE_RUN` | VERIFIED: `NOW.md` head, `FOUNDATION_MODEL_GATE004_PREPARATION.md`, `EXECUTION_MANIFEST.json` (`status: GO_DESIGN_ONLY`, `pre_run_status: NO-GO_PRE_RUN`, `execution_ready: false`, `execution_authorized: false`, `claim_created: false`, `proposed_command: null`) |
| Full-scale GPU run not authorized | VERIFIED: same manifest; no `CAMPAIGN_CLAIM.json` for Gate004 |
| Model A remains mandatory baseline | VERIFIED: `FOUNDATION_DECISION.md`, preparation report |
| Primitive FP32/BF16 GO valid only in original scope | VERIFIED: `FOUNDATION_BF16_001_RESULT.md`, `NEXT_STEPS` |
| Model B has unresolved precision blockers | VERIFIED: B full/token FAIL (36 elements); CPU BF16 logit relL2 0.08744 and selected b-gradient relL2 0.34456 vs draft targets 0.05/0.15 |
| CPU mock is not GPU evidence; language quality not established | VERIFIED: stated in preparation report |

No newer committed decision exists. Newer work is the preregistration commit `f332d74` ("Preregister fixed-weight CPU precision diagnostics and confirmation rules") and **uncommitted** results (§8). These do not change Gate004 status.

## 8. Uncommitted work found in the tree (preserved, not committed)

140 untracked files: `tools/fetch_precision_registry001.py`, `tools/fetch_precision_upstream001.py`, and 138 files under `results/foundation_model_precision_audit_001/…` (note: `results/foundation_model_precision_audit_001/tests/{test_precision001.py,UNIT_001.log}` ARE committed at `f332d74`; the other 140 files are untracked): exploratory run001 outputs, FP32 trace ledger and 41.7 MiB `operation_witness.pt`, downloaded third-party arXiv HTML and GitHub sources, a CPU pre-run review, `P8_PLAN.json`, `SELECTION.json`, `HISTORICAL_SHA256.json`.

Observed content (from reading the JSON files):
- exploratory run `COMPLETED`, wall 271.78 s, 10 cells (A P0; B P0–P8);
- scores: A/P0 0.2007; B/P0 2.2971; P1 1.5711; P2 2.1882; P3 1.5840; P4 2.1332; P5 1.8567; P6 1.4040; P7 1.4650; P8 (islands `out_gate`+`residual`) **1.3426**; `exploratory_targets_met=false` for the selected P8; protocol says a candidate that misses targets "cannot upgrade readiness";
- `confirmation_17/33` fixtures exist but no confirmation-run output is present; selection JSON states `before_confirmation: true`;
- `CPU_STAGE_OVERLAP_OBSERVATION.json` records a protocol deviation (trace and exploratory parent invocations overlapped; "no silent replay");
- the review file records follow-ups (verify traced full logits against saved historical tensors; record operand dtypes per policy; P4 FP32 qk/core needs separate GPU qualification).

Status: **UNREVIEWED, INCOMPLETE** research workspace of a previous agent. This task backed it up (SHA256 manifest in `/home/eldos/genesis_lab_backups/pre_init_2026-11-26_f332d74/`), left it untouched on disk, and did **not** commit, push, or interpret it as a result. Whether to freeze it as a record is an owner/next-agent decision (`GEN-003`).

## 9. Contradictions and stale statements recorded (not silently resolved)

1. `README.md` (2026-11-17) and `NOW.md`/`GENESIS_STATUS.md` describe different stages; `README.md` still says no remote repository exists and describes GL0 first. The legacy README is preserved at `docs/audit/LEGACY_README_2026-11-17.md`.
2. `research/hypotheses/HYP-001-gated-delta-hybrid.md` header still reads "PREREGISTERED / AWAITING APPROVAL" although EXP-001 has executed and was negative; it also cites the withdrawn Impossibility Triangle. `research/sources/VERIFICATION_REGISTRY.md` still labels it VERIFIED; the correction lives in `research/audit_001.md`. Neither frozen file was edited; the new registries record the corrected status.
3. `research/research_log.md` entry 003 vs 004 (theorem VERIFIED then withdrawn) — retained by design.
4. Test counts differ between documents because each report counts a different scope; no unified suite-green claim is made (documents themselves say so).
5. Some reports are in Russian, others in English.

## 10. Conclusion

The repository is a coherent, strictly-linear, evidence-rich research history with consistent negative-result preservation. It contained no secrets, no nested repositories, no remotes. Main risks for continuity: stale top-level README, stacked status files, one unreviewed uncommitted diagnostic workspace, multiple parallel naming schemes, and an owner-level license decision (no license file exists).
