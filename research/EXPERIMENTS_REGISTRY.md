# Experiment registry

Single index of every experiment and audit in the repository. It **indexes** existing records (it does not replace them) — the protocol/result documents linked per row are authoritative. Fields not recorded in the index are labelled `NOT_RECORDED` or `UNKNOWN`; they are never guessed. Reproduction notes never authorize a GPU run: campaigns marked **DO NOT REPLAY** are consumed (`AGENTS.md` §5.6). Counts of tests refer to the CPU re-run of 2026-11-26 in `docs/audit/INITIAL_REPOSITORY_AUDIT.md` §4.

## Summary

| ID | Final decision | Source commit(s) |
|---|---|---|
| [GL0](#gl0) | Technical PASS; architecture advantage INCONCLUSIVE | freeze 828b3d3 |
| [ANTIGRAVITY-AUDIT-001](#antigravity-audit-001) | NO-GO (closed) | NOT_RECORDED in this registry (see protocol/report) |
| [TASK-002-AUDIT-001](#task-002-audit-001) | Refine problem statement; training not ready at that time | base ed89fac with then-uncommitted integration (audit_001 §1) |
| [EXP-001](#exp-001) | No architecture advantage; no useful recall learning shown at this budget | freeze b5a106be66b6c49482d5fafe8fbb2ef810fdb3e6 |
| [EXP-002](#exp-002) | Narrow qualification PASS; all-strata FAIL; general rule not learned | sources 5e2738b |
| [PRIOR-ART-AUDIT-001](#prior-art-audit-001) | Continue only as labelled replication/diagnostic with new protocol | base 068c33f |
| [EXP-003-DESIGN](#exp-003-design) | GO_DESIGN_ONLY | freeze d17930a |
| [EXP-003-Q1-PILOT](#exp-003-q1-pilot) | Topology effect INCONCLUSIVE; scaling NO-GO | freeze 8650fa1 |
| [FOUNDATION-SELECTION-001](#foundation-selection-001) | Engineering direction, not a quality/speed winner | freeze eabd91c |
| [FOUNDATION-ENGINEERING-001](#foundation-engineering-001) | ENGINEERING NO-GO at CUDA intake (not B rejection) | source 511d570 |
| [FOUNDATION-CUDA-DIAGNOSTIC-002](#foundation-cuda-diagnostic-002) | COMPLETED; cause of gap unresolved | source 2f537bb |
| [FOUNDATION-KERNEL-003](#foundation-kernel-003) | CONSTRAINT_BLOCKED / NO-GO for 256 MiB contract | source 765b8e7 |
| [FOUNDATION-KERNEL-003-A001](#foundation-kernel-003-a001) | PARTIAL; claim consumed | freeze d0fabef |
| [FOUNDATION-KERNEL-003-A002](#foundation-kernel-003-a002) | PARTIAL; claim consumed | source 4a9ed65 |
| [FOUNDATION-KERNEL-MISSING-001](#foundation-kernel-missing-001) | GO_DESIGN_ONLY | freeze fc96f97 |
| [FOUNDATION-FP32-BACKWARD-001](#foundation-fp32-backward-001) | PARTIAL before GPU worker | source bacb5cd |
| [FOUNDATION-FP32-BACKWARD-002](#foundation-fp32-backward-002) | PARTIAL | source 132a8bb |
| [FOUNDATION-FP32-BACKWARD-003](#foundation-fp32-backward-003) | PARTIAL | source 8e547fa |
| [FOUNDATION-FP32-JIT-CACHE-AUDIT-004](#foundation-fp32-jit-cache-audit-004) | GO_DESIGN_ONLY | 3cb4b83 |
| [FOUNDATION-FP32-BACKWARD-005](#foundation-fp32-backward-005) | FP32 qualification PASS; OVERALL_PRIMITIVE_GATE PARTIAL then | freeze 5b86069 |
| [FOUNDATION-BF16-001](#foundation-bf16-001) | BF16 PASS; OVERALL_PRIMITIVE_GATE GO within the small frozen configuration | freeze 2a752c8 |
| [FOUNDATION-MODEL-GATE004](#foundation-model-gate004) | GO_DESIGN_ONLY / NO-GO_PRE_RUN | freeze c1937285a75376dab4ee8af8a3b3d920d7aa3f3e |
| [FOUNDATION-MODEL-PRECISION-UPSTREAM-001](#foundation-model-precision-upstream-001) | UNDER_INVESTIGATION — no decision | preregistration f332d74 (committed). Outputs uncommitted at audit time |

## GL0

- **Experiment ID:** GL0
- **Objective:** Technically qualify a small memory test bench and run four families on tiny budgets
- **Hypothesis:** No architecture hypothesis tested; technical qualification only (frozen criteria in protocol)
- **Protocol:** research/PROTOCOL.md
- **Baseline:** Transformer vs GRU vs SelectiveSSM vs HGM (no designated baseline)
- **Model configuration:** genesis_lab/models.py; configs/smoke.json; 18–22K parameters per model
- **Seeds:** 101,102,103
- **Data provenance:** Procedural single-query recall (genesis_lab/data.py), 128 train examples / 4096 tokens, 8 dev examples per length reused
- **Software versions:** Python 3.12.13, torch 2.13.0+cu130, numpy 2.5.4 (requirements-lock.txt)
- **Hardware:** RTX 4050 Laptop 6141 MiB, SM89, driver 591.62, CUDA 13.0 (docs: infrastructure/ENVIRONMENT.md)
- **Compute budget:** Limit 1000 s; actual 37.902 s outer
- **Acceptance criteria:** Frozen technical criteria in research/PROTOCOL.md
- **Source commit:** freeze 828b3d3; replay tool fbe6429; evidence f30f002; report ed89fac
- **Artifact hashes:** results/gl0_smoke/hashes.json (26 files), verification_hashes.json (6)
- **Actual results:** 12/12 runs complete, 18 tests pass, 480/480 predictions replayed; accuracy 0–8.33% vs chance 3.125%
- **Final decision:** Technical PASS; architecture advantage INCONCLUSIVE
- **Limitations:** 24 predictions per entry from same 8 examples; dense mask; Python scan; replay shares model code
- **Reproduction instructions:** Historical commands in README (GL0 section of docs/audit/LEGACY_README_2026-11-17.md); CPU-capable: tools/replay_checkpoints.py results/gl0_smoke --device cpu (not re-run by this task)

## ANTIGRAVITY-AUDIT-001

- **Experiment ID:** ANTIGRAVITY-AUDIT-001
- **Objective:** Falsification-first triage of external SG-GDN draft
- **Hypothesis:** SG-GDN draft is runnable as specified (refuted)
- **Protocol:** research/HYPODIVE_TRIAGE.md
- **Baseline:** canonical Gated DeltaNet equation
- **Model configuration:** CPU-only script tools/audit_antigravity.py
- **Seeds:** NOT_RECORDED in this registry (see protocol/report)
- **Data provenance:** External draft files (4 files, outside this repo)
- **Software versions:** Python 3.12.13, torch 2.13.0+cu130, numpy 2.5.4 (requirements-lock.txt)
- **Hardware:** CPU
- **Compute budget:** 0 training steps
- **Acceptance criteria:** Counterexamples reproduced
- **Source commit:** NOT_RECORDED in this registry (see protocol/report)
- **Artifact hashes:** results/antigravity_audit_001/source_hashes.json (references files NOT in this repository)
- **Actual results:** Reproduced: missing classes/generators; zero-neuron reset bug; memory ratio 16.00× not 21.33×; algebraic mismatch with canonical GDN; surprise higher on noise
- **Final decision:** NO-GO (closed)
- **Limitations:** Audited a draft, not GENESIS code
- **Reproduction instructions:** python tools/audit_antigravity.py needs the external draft folder (not available) → not reproducible from this repository alone (draft files absent)

## TASK-002-AUDIT-001

- **Experiment ID:** TASK-002-AUDIT-001
- **Objective:** Scientific audit of research infrastructure and EXP-001 plan
- **Hypothesis:** n/a (audit)
- **Protocol:** research/audit_001.md
- **Baseline:** primary sources
- **Model configuration:** tools/audit_exp001.py CPU auditor
- **Seeds:** NOT_RECORDED in this registry (see protocol/report)
- **Data provenance:** 10 agent originals saved in research/reports/audit001_originals/ (manifest.json)
- **Software versions:** Python 3.12.13, torch 2.13.0+cu130, numpy 2.5.4 (requirements-lock.txt)
- **Hardware:** CPU
- **Compute budget:** 0 training
- **Acceptance criteria:** n/a
- **Source commit:** base ed89fac with then-uncommitted integration (audit_001 §1); preserved by 119c093
- **Artifact hashes:** research/reports/audit001_originals/manifest.json; results/exp001_audit_001/checks.json
- **Actual results:** Withdrawn theorem corrected; 27 tests passing; 1024 diagnostic examples checked; three full NotebookLM reports absent
- **Final decision:** Refine problem statement; training not ready at that time
- **Limitations:** Source texts missing; GENESIS Core-1 UNVERIFIED
- **Reproduction instructions:** python tools/audit_exp001.py (CPU) — not re-run by this task

## EXP-001

- **Experiment ID:** EXP-001
- **Objective:** Four-model MQAR pilot (Transformer, DeltaNet, Gated DeltaNet, Hybrid) on one seed
- **Hypothesis:** HYP-001 (hybrid/delta memory advantage on overwrite recall)
- **Protocol:** experiments/EXP-001/PILOT_PROTOCOL.md; experiments/EXP-001/AUDIT_AMENDMENT_001.md
- **Baseline:** Transformer (also GRU in draft)
- **Model configuration:** src/genesis/memory_models.py; 1,101,888 / 1,097,672 / 1,099,216 / 1,099,600 parameters; d192, 2 layers
- **Seeds:** initialization 42 (single)
- **Data provenance:** 400 procedural train examples, 76 test sequences/304 answers, T128, grammar oracle
- **Software versions:** Python 3.12.13, torch 2.13.0+cu130, numpy 2.5.4 (requirements-lock.txt)
- **Hardware:** RTX 4050 Laptop 6141 MiB, SM89, driver 591.62, CUDA 13.0 (docs: infrastructure/ENVIRONMENT.md)
- **Compute budget:** Calibration 24.700 s; pilot 580.570 s < 720 s
- **Acceptance criteria:** Frozen in PILOT_PROTOCOL.md
- **Source commit:** freeze b5a106be66b6c49482d5fafe8fbb2ef810fdb3e6; raw f05cf81; report 69e1f8e
- **Artifact hashes:** results/EXP-001/raw_manifest.json (40 files); experiments/EXP-002/PROTECTED.json also hashes 70 EXP-001 files
- **Actual results:** Correct answers 3/304, 1/304, 4/304, 0/304; 0/38 overwritten keys for all; replay 1216/1216
- **Final decision:** No architecture advantage; no useful recall learning shown at this budget
- **Limitations:** One seed; FFN widths differ; baseline cache over-retains storage; replay shares code; agent review only
- **Reproduction instructions:** CPU replay: experiments/EXP-001 README (replay on CPU); not re-run by this task

## EXP-002

- **Experiment ID:** EXP-002
- **Objective:** Test whether the unchanged EXP-001 Transformer can learn key-dependent recall
- **Hypothesis:** H1/H2 narrow learning criteria (registered); general rule not hypothesised as pass
- **Protocol:** experiments/EXP-002/PROTOCOL.md
- **Baseline:** Transformer 1,101,888 parameters
- **Model configuration:** experiments/EXP-002/config.json; curriculum A2→A4, LR 0.001, 1000 steps
- **Seeds:** init 42; data seeds 22001/23001/24001/25001
- **Data provenance:** Disjoint procedural splits; final data committed before training (procedural seal)
- **Software versions:** Python 3.12.13, torch 2.13.0+cu130, numpy 2.5.4 (requirements-lock.txt)
- **Hardware:** RTX 4050 Laptop 6141 MiB, SM89, driver 591.62, CUDA 13.0 (docs: infrastructure/ENVIRONMENT.md)
- **Compute budget:** Calibration external timeout 365 s (exit 124, one arm censored); fresh training 33.643081 s
- **Acceptance criteria:** Registered H1/H2 and all-strata gate in PROTOCOL.md
- **Source commit:** sources 5e2738b; data/seal 19c9206; selection d979cc5; weights fc8f54a; raw c612de0; report 068c33f
- **Artifact hashes:** experiments/EXP-002/PROTECTED.json (70); results/EXP-002/raw_manifest.json
- **Actual results:** Primary 256/256; query pairs 64/64; all strata 900/1280; new bindings 0/78 (post-hoc), overwritten key 17/64; replay 1280/1280
- **Final decision:** Narrow qualification PASS; all-strata FAIL; general rule not learned
- **Limitations:** One seed; strata correlated; final test consumed; calibration incident INCIDENT_001
- **Reproduction instructions:** CPU audit: experiments/EXP-002/audit.py (not re-run by this task)

## PRIOR-ART-AUDIT-001

- **Experiment ID:** PRIOR-ART-AUDIT-001
- **Objective:** Check novelty of memory/binding directions against primary literature
- **Hypothesis:** n/a (audit)
- **Protocol:** research/PRIOR_ART_AUDIT.md
- **Baseline:** seven primary works
- **Model configuration:** none used (CPU only)
- **Seeds:** n/a
- **Data provenance:** Primary papers/code, versions pinned in research/literature/prior_art_audit_20261117.json
- **Software versions:** n/a
- **Hardware:** CPU
- **Compute budget:** No training
- **Acceptance criteria:** Novelty matrix
- **Source commit:** base 068c33f; branch tip 4b3e1da
- **Artifact hashes:** research/literature/prior_art_audit_20261117.json (hashes of fetched sources)
- **Actual results:** No claim POTENTIALLY_NEW; MQAR, binding, GDN+SWA known
- **Final decision:** Continue only as labelled replication/diagnostic with new protocol
- **Limitations:** Access limits (OpenReview 403, PNAS SI unavailable); code not run
- **Reproduction instructions:** Reading task; no execution

## EXP-003-DESIGN

- **Experiment ID:** EXP-003-DESIGN
- **Objective:** Show a degree-matched binding-support topology contrast is feasible
- **Hypothesis:** Design feasibility (no neural effect hypothesis)
- **Protocol:** experiments/EXP-003/PROTOCOL_DRAFT.md; research/Q1_DESIGN_AUDIT.md
- **Baseline:** n/a
- **Model configuration:** experiments/EXP-003/graph_design.py
- **Seeds:** design replay (deterministic)
- **Data provenance:** Generated graphs: two connected non-isomorphic 3-regular 5+5/15-edge graphs
- **Software versions:** Python 3.12.13, torch 2.13.0+cu130, numpy 2.5.4 (requirements-lock.txt)
- **Hardware:** CPU
- **Compute budget:** CPU 3.153123421 s
- **Acceptance criteria:** Oracle/balance/leakage checks
- **Source commit:** freeze d17930a; raw 661b815; report c85c194
- **Artifact hashes:** experiments/EXP-003/PROTECTED.json (197); design.json SHA256 9bb863bd7e57e949750d5d7b1cd63b88bd10455a453c8f645c71bfc3e64c6507
- **Actual results:** GO_DESIGN_ONLY; independent replay byte-identical
- **Final decision:** GO_DESIGN_ONLY
- **Limitations:** Support structure/frequencies/cycles co-vary; no isolated λ2 causality
- **Reproduction instructions:** python experiments/EXP-003/graph_design.py (CPU) — not re-run by this task; tests re-run: 16 passed

## EXP-003-Q1-PILOT

- **Experiment ID:** EXP-003-Q1-PILOT
- **Objective:** Baseline qualification and one-pair learning pilot of two support topologies
- **Hypothesis:** Directional: topology A better by ≥5 pp (unsupported)
- **Protocol:** experiments/EXP-003/PROTOCOL_FROZEN.md; experiments/EXP-003/configs/q1_pilot_001.json
- **Baseline:** Original 1,101,888-parameter Transformer
- **Model configuration:** 900 paired steps, batch 16, T32, AdamW 0.001
- **Seeds:** init 42; data 41031/41041/41051/41061/41071
- **Data provenance:** Prospective corpus results/EXP-003/prospective_001 (development.json.gz, sealed_final.json.gz)
- **Software versions:** Python 3.12.13, torch 2.13.0+cu130, numpy 2.5.4 (requirements-lock.txt)
- **Hardware:** RTX 4050 Laptop 6141 MiB, SM89, driver 591.62, CUDA 13.0 (docs: infrastructure/ENVIRONMENT.md)
- **Compute budget:** Parent wall 102.011 s < 600 s
- **Acceptance criteria:** Frozen success gate in protocol
- **Source commit:** freeze 8650fa1; raw f1a57b1; report b9ffc32
- **Artifact hashes:** experiments/EXP-003/PILOT_PROTECTED.json (305); results/EXP-003/learning_001/MANIFEST.json
- **Actual results:** ID 1440/1440 each; common-held macro A 22.9261% vs B 32.03125% (A−B −9.1051 pp, 95% conditional interval includes 0)
- **Final decision:** Topology effect INCONCLUSIVE; scaling NO-GO
- **Limitations:** One trained pair; correlated queries; final consumed
- **Reproduction instructions:** CPU audit: experiments/EXP-003/audit_learning.py (replay of checkpoints) — not re-run; test_learning_audit 1 passed

## FOUNDATION-SELECTION-001

- **Experiment ID:** FOUNDATION-SELECTION-001
- **Objective:** Select a foundation candidate family from primary sources and cost arithmetic
- **Hypothesis:** n/a (analytical)
- **Protocol:** research/FOUNDATION_DECISION.md
- **Baseline:** A (dense GQA)
- **Model configuration:** tools/foundation_costs.py; 12 designs (A/B/C × S/M/L/XL)
- **Seeds:** n/a
- **Data provenance:** Seven papers, six cards/configs, eleven repos (research/foundation_sources)
- **Software versions:** Python 3.12.13, torch 2.13.0+cu130, numpy 2.5.4 (requirements-lock.txt)
- **Hardware:** CPU/meta shapes
- **Compute budget:** 0.127431096 s interval
- **Acceptance criteria:** Meta-shape counts agree with formulas
- **Source commit:** freeze eabd91c; evidence 75b7abf; report 6b41653
- **Artifact hashes:** research/foundation_sources/PROTECTED.json; results/foundation_selection_001/
- **Actual results:** B target / A baseline / C deferred
- **Final decision:** Engineering direction, not a quality/speed winner
- **Limitations:** Analytical estimates only; custom licenses; some counts unresolved
- **Reproduction instructions:** python tools/foundation_costs.py (CPU); tests/test_foundation_costs.py 4 passed

## FOUNDATION-ENGINEERING-001

- **Experiment ID:** FOUNDATION-ENGINEERING-001
- **Objective:** Engineering gate: CPU A/B implementations, then CUDA/FLA checks
- **Hypothesis:** Gate criteria in protocol
- **Protocol:** experiments/FOUNDATION-ENGINEERING-001/PROTOCOL.md
- **Baseline:** A
- **Model configuration:** src/genesis/foundation.py; A 69,744,640 / B 68,693,584 parameters
- **Seeds:** NOT_RECORDED in this registry (see protocol/report)
- **Data provenance:** Synthetic IDs
- **Software versions:** Python 3.12.13, torch 2.13.0+cu130, numpy 2.5.4 (requirements-lock.txt)
- **Hardware:** RTX 4050 Laptop 6141 MiB, SM89, driver 591.62, CUDA 13.0 (docs: infrastructure/ENVIRONMENT.md) (stopped at intake)
- **Compute budget:** Parent wall 6.775760917 s (run002)
- **Acceptance criteria:** PROTOCOL.md
- **Source commit:** source 511d570; run001 parser failure d12af8d; amendment f93b7ce; run002 failure raw f648e6e; report cee2b12; freeze 4cee8e4
- **Artifact hashes:** experiments/FOUNDATION-ENGINEERING-001/PROTECTED.json (386)
- **Actual results:** CPU 110 tests pass; CUDA free < 5120 MiB after init → NO-GO at intake; 0 GPU timings
- **Final decision:** ENGINEERING NO-GO at CUDA intake (not B rejection)
- **Limitations:** Exact free bytes not saved before assertion
- **Reproduction instructions:** Not reproducible as GPU run; CPU tests: tests/test_foundation_engineering.py 17 passed

## FOUNDATION-CUDA-DIAGNOSTIC-002

- **Experiment ID:** FOUNDATION-CUDA-DIAGNOSTIC-002
- **Objective:** Diagnose the CUDA free-memory readiness failure
- **Hypothesis:** Failure reproduces in fresh processes
- **Protocol:** experiments/FOUNDATION-CUDA-DIAGNOSTIC-002/PROTOCOL.md
- **Baseline:** n/a
- **Model configuration:** tools/foundation_cuda_diagnostic.py; 3 fresh workers
- **Seeds:** n/a
- **Data provenance:** none (no tensors)
- **Software versions:** Python 3.12.13, torch 2.13.0+cu130, numpy 2.5.4 (requirements-lock.txt)
- **Hardware:** RTX 4050 Laptop 6141 MiB, SM89, driver 591.62, CUDA 13.0 (docs: infrastructure/ENVIRONMENT.md)
- **Compute budget:** Parent 16.474064291 s < 120 s
- **Acceptance criteria:** PROTOCOL.md
- **Source commit:** source 2f537bb; raw 7e98c3f; report 737948e; freeze 134e74e
- **Artifact hashes:** experiments/FOUNDATION-CUDA-DIAGNOSTIC-002/PROTECTED.json (435)
- **Actual results:** CUDA free 5,318,377,472 B (5072 MiB) in 3/3; 5120 MiB minimum missed by 48 MiB; paired NVIDIA gap 768 MiB
- **Final decision:** COMPLETED; cause of gap unresolved
- **Limitations:** Physical/WSL cause unresolved
- **Reproduction instructions:** Consumed GPU diagnostic — not re-run

## FOUNDATION-KERNEL-003

- **Experiment ID:** FOUNDATION-KERNEL-003
- **Objective:** Qualify optimized GDN kernel under 256 MiB additional-allocation contract
- **Hypothesis:** Contract feasible
- **Protocol:** experiments/FOUNDATION-KERNEL-003/PROTOCOL.md
- **Baseline:** CPU oracles
- **Model configuration:** FLA 0.6.0 generic Triton
- **Seeds:** NOT_RECORDED in this registry (see protocol/report)
- **Data provenance:** experiments/FOUNDATION-KERNEL-003/preflight fixtures
- **Software versions:** Python 3.12.13, torch 2.13.0+cu130, numpy 2.5.4 (requirements-lock.txt), triton 3.7.1, FLA 0.6.0 generic Triton (vetted wheel)
- **Hardware:** none executed
- **Compute budget:** 256 MiB proposed (infeasible)
- **Acceptance criteria:** PROTOCOL.md
- **Source commit:** source 765b8e7; static stop evidence a88ab17; report 734490c
- **Artifact hashes:** experiments/FOUNDATION-KERNEL-003/PRESERVED_FILES.json (471)
- **Actual results:** Triton autotune allocates 256 MiB L2-flush buffer → cap impossible; 130 CPU tests pass
- **Final decision:** CONSTRAINT_BLOCKED / NO-GO for 256 MiB contract
- **Limitations:** No GPU kernel run
- **Reproduction instructions:** Static; no GPU

## FOUNDATION-KERNEL-003-A001

- **Experiment ID:** FOUNDATION-KERNEL-003-A001
- **Objective:** Rerun under 512 MiB/1 GiB free/300 s
- **Hypothesis:** As KERNEL-003
- **Protocol:** experiments/FOUNDATION-KERNEL-003/amendments/A001
- **Baseline:** CPU oracles
- **Model configuration:** same
- **Seeds:** NOT_RECORDED in this registry (see protocol/report)
- **Data provenance:** same
- **Software versions:** Python 3.12.13, torch 2.13.0+cu130, numpy 2.5.4 (requirements-lock.txt), triton 3.7.1, FLA 0.6.0 generic Triton (vetted wheel)
- **Hardware:** RTX 4050 Laptop 6141 MiB, SM89, driver 591.62, CUDA 13.0 (docs: infrastructure/ENVIRONMENT.md)
- **Compute budget:** 512 MiB / 1 GiB free / 300 s
- **Acceptance criteria:** amendment protocol
- **Source commit:** freeze d0fabef; raw 291f079; interpretation 3bf5c7a
- **Artifact hashes:** experiments/FOUNDATION-KERNEL-003/amendments/A001/PRESERVED_FILES.json (524)
- **Actual results:** Initial nvidia-smi query timed out (1 s limit, 1.61 s observed); worker never launched; 2.165812110 s
- **Final decision:** PARTIAL; claim consumed
- **Limitations:** Observability deadline, not a CUDA/GDN failure
- **Reproduction instructions:** DO NOT REPLAY

## FOUNDATION-KERNEL-003-A002

- **Experiment ID:** FOUNDATION-KERNEL-003-A002
- **Objective:** Bounded GPU campaign with revised observation
- **Hypothesis:** FP32 forward/backward primitive
- **Protocol:** experiments/FOUNDATION-KERNEL-003/amendments/A002
- **Baseline:** FP64 oracles
- **Model configuration:** B1/T64/H2/K=V32 chunk
- **Seeds:** NOT_RECORDED in this registry (see protocol/report)
- **Data provenance:** preflight fixtures
- **Software versions:** Python 3.12.13, torch 2.13.0+cu130, numpy 2.5.4 (requirements-lock.txt), triton 3.7.1, FLA 0.6.0 generic Triton (vetted wheel)
- **Hardware:** RTX 4050 Laptop 6141 MiB, SM89, driver 591.62, CUDA 13.0 (docs: infrastructure/ENVIRONMENT.md)
- **Compute budget:** 300 s; outer 280.96 s
- **Acceptance criteria:** A002 protocol
- **Source commit:** source 4a9ed65; review f29de69; raw 7561f70; audit 147f91f
- **Artifact hashes:** experiments/FOUNDATION-KERNEL-003/amendments/A002/PRESERVED_FILES.json (546); results/foundation_kernel_003/A002/RAW_SHA256.json (482)
- **Actual results:** FP32 forward recurrent/chunk 16 matrices each PASS, 192 comparisons PASS, 250 witnesses re-checked on CPU; backward JIT hit deadline
- **Final decision:** PARTIAL; claim consumed
- **Limitations:** No gradients/BF16/steady timing/final memory
- **Reproduction instructions:** DO NOT REPLAY

## FOUNDATION-KERNEL-MISSING-001

- **Experiment ID:** FOUNDATION-KERNEL-MISSING-001
- **Objective:** Design remaining qualification stages without GPU
- **Hypothesis:** n/a (design)
- **Protocol:** experiments/FOUNDATION-KERNEL-MISSING-001/PROTOCOL.md
- **Baseline:** n/a
- **Model configuration:** static cache/dependency review
- **Seeds:** n/a
- **Data provenance:** A002 cache inventory
- **Software versions:** Python 3.12.13, torch 2.13.0+cu130, numpy 2.5.4 (requirements-lock.txt)
- **Hardware:** CPU
- **Compute budget:** No GPU
- **Acceptance criteria:** independent design review
- **Source commit:** freeze fc96f97; report bfb6280
- **Artifact hashes:** experiments/FOUNDATION-KERNEL-MISSING-001/PRESERVED_FILES.json (1068); results/foundation_kernel_missing_001/ARTIFACT_SHA256.json
- **Actual results:** ≈73 new compile candidates; mean-based 337.575 s vs 300 s budget; execution rejected
- **Final decision:** GO_DESIGN_ONLY
- **Limitations:** Estimates
- **Reproduction instructions:** CPU static

## FOUNDATION-FP32-BACKWARD-001

- **Experiment ID:** FOUNDATION-FP32-BACKWARD-001
- **Objective:** FP32 backward/gradient/memory/timing gate
- **Hypothesis:** Gate in protocol
- **Protocol:** experiments/FOUNDATION-FP32-BACKWARD-001/PROTOCOL.md
- **Baseline:** FP64 oracles
- **Model configuration:** B1/T64/H2/K=V32
- **Seeds:** NOT_RECORDED in this registry (see protocol/report)
- **Data provenance:** preflight fixtures
- **Software versions:** Python 3.12.13, torch 2.13.0+cu130, numpy 2.5.4 (requirements-lock.txt), triton 3.7.1, FLA 0.6.0 generic Triton (vetted wheel)
- **Hardware:** RTX 4050 Laptop 6141 MiB, SM89, driver 591.62, CUDA 13.0 (docs: infrastructure/ENVIRONMENT.md)
- **Compute budget:** Outer 8.44 s
- **Acceptance criteria:** PROTOCOL.md
- **Source commit:** source bacb5cd; review 0228dd8; raw 47b7ab4; report 0dace35
- **Artifact hashes:** experiments/FOUNDATION-FP32-BACKWARD-001/PRESERVED_FILES.json (1088); results/foundation_fp32_backward_001/RAW_SHA256.json
- **Actual results:** Mandatory nvidia-smi observation missed 2.9 s window; 0 workers, 0 kernels
- **Final decision:** PARTIAL before GPU worker
- **Limitations:** Cause (driver vs parent latency) not attributable
- **Reproduction instructions:** DO NOT REPLAY

## FOUNDATION-FP32-BACKWARD-002

- **Experiment ID:** FOUNDATION-FP32-BACKWARD-002
- **Objective:** CUDA-first intake with isolated telemetry
- **Hypothesis:** Gate in protocol
- **Protocol:** experiments/FOUNDATION-FP32-BACKWARD-002/PROTOCOL.md
- **Baseline:** FP64 oracles
- **Model configuration:** same
- **Seeds:** NOT_RECORDED in this registry (see protocol/report)
- **Data provenance:** same
- **Software versions:** Python 3.12.13, torch 2.13.0+cu130, numpy 2.5.4 (requirements-lock.txt), triton 3.7.1, FLA 0.6.0 generic Triton (vetted wheel)
- **Hardware:** RTX 4050 Laptop 6141 MiB, SM89, driver 591.62, CUDA 13.0 (docs: infrastructure/ENVIRONMENT.md)
- **Compute budget:** Outer 20.02 s
- **Acceptance criteria:** PROTOCOL.md
- **Source commit:** source 132a8bb; review d34b3e3; raw a5ed971; report f029594
- **Artifact hashes:** experiments/FOUNDATION-FP32-BACKWARD-002/PRESERVED_FILES.json (1131)
- **Actual results:** Intake PASS, 5 verified cache hits; TypeError (duplicate path arg) in inherited logger before backward
- **Final decision:** PARTIAL
- **Limitations:** No gradients/timing
- **Reproduction instructions:** DO NOT REPLAY

## FOUNDATION-FP32-BACKWARD-003

- **Experiment ID:** FOUNDATION-FP32-BACKWARD-003
- **Objective:** Same gate with repaired logger
- **Hypothesis:** Gate in protocol
- **Protocol:** experiments/FOUNDATION-FP32-BACKWARD-003/PROTOCOL.md
- **Baseline:** FP64 oracles
- **Model configuration:** same
- **Seeds:** NOT_RECORDED in this registry (see protocol/report)
- **Data provenance:** same
- **Software versions:** Python 3.12.13, torch 2.13.0+cu130, numpy 2.5.4 (requirements-lock.txt), triton 3.7.1, FLA 0.6.0 generic Triton (vetted wheel)
- **Hardware:** RTX 4050 Laptop 6141 MiB, SM89, driver 591.62, CUDA 13.0 (docs: infrastructure/ENVIRONMENT.md)
- **Compute budget:** Outer 281.18 s; work cutoff ~280 s
- **Acceptance criteria:** PROTOCOL.md
- **Source commit:** source 8e547fa; review af08adc; raw 68d6750; report 5e3f11a
- **Artifact hashes:** experiments/FOUNDATION-FP32-BACKWARD-003/PRESERVED_FILES.json (1186)
- **Actual results:** 21 compiler returns (10 hits + 11 cold) summed 254.939714875 s; first backward JIT exceeded deadline
- **Final decision:** PARTIAL
- **Limitations:** Deadline not OOM/bug
- **Reproduction instructions:** DO NOT REPLAY

## FOUNDATION-FP32-JIT-CACHE-AUDIT-004

- **Experiment ID:** FOUNDATION-FP32-JIT-CACHE-AUDIT-004
- **Objective:** CPU audit of FP32 JIT cache and remaining compile cost
- **Hypothesis:** n/a (audit)
- **Protocol:** research/FOUNDATION_FP32_JIT_CACHE_AUDIT_004.md
- **Baseline:** n/a
- **Model configuration:** tools/audit_foundation_fp32_jit004.py
- **Seeds:** n/a
- **Data provenance:** Saved caches/results
- **Software versions:** Python 3.12.13, torch 2.13.0+cu130, numpy 2.5.4 (requirements-lock.txt)
- **Hardware:** CPU
- **Compute budget:** No GPU
- **Acceptance criteria:** independent review
- **Source commit:** 3cb4b83; cba6999
- **Artifact hashes:** results/foundation_fp32_jit_cache_audit_004/FINAL_SHA256.json (differs only on live-status files)
- **Actual results:** 67 complete groups/469 child paths verified; scenarios 85.749/208.761/569.597 s; 300 s not justified
- **Final decision:** GO_DESIGN_ONLY
- **Limitations:** Unvisited counts unknown
- **Reproduction instructions:** python tools/audit_foundation_fp32_jit004.py (needs private cache); tests 6 passed

## FOUNDATION-FP32-BACKWARD-005

- **Experiment ID:** FOUNDATION-FP32-BACKWARD-005
- **Objective:** Authorized FP32 chunk-GDN forward/backward qualification
- **Hypothesis:** Gate in protocol
- **Protocol:** experiments/FOUNDATION-FP32-BACKWARD-005/PROTOCOL.md
- **Baseline:** Two FP64 oracles (scan, triangular)
- **Model configuration:** B1/T64/H2/K=V32 chunk64; two beta regimes (0.1,0.9),(0.1,1.9); two repeats; six gradients
- **Seeds:** Fixture-based (see CONFIG.json)
- **Data provenance:** experiments/FOUNDATION-KERNEL-003/preflight fixtures
- **Software versions:** Python 3.12.13, torch 2.13.0+cu130, numpy 2.5.4 (requirements-lock.txt), triton 3.7.1, FLA 0.6.0 generic Triton (vetted wheel)
- **Hardware:** RTX 4050 Laptop 6141 MiB, SM89, driver 591.62, CUDA 13.0 (docs: infrastructure/ENVIRONMENT.md)
- **Compute budget:** Whole 83.631 s of 600 s; peak additional allocated 268,750,848 B
- **Acceptance criteria:** Elementwise abs ≤ 2e-6 + 0.02·|ref| AND rel-L2 ≤ 0.02; forward/state atol 5e-4, rtol 0.003
- **Source commit:** freeze 5b86069; launch 32c84ac; raw e7ec2af; audit be76c58; handoff afdbb7e
- **Artifact hashes:** experiments/FOUNDATION-FP32-BACKWARD-005/EXECUTION_MANIFEST_SHA256.txt = 1d86253a336d2230ce85f94b1335100ea85a512c1e80ec5c878335d31c209320; results/foundation_fp32_backward_005/run001/RAW_SHA256.json (36)
- **Actual results:** All 48 gradient/oracle comparisons PASS (worst ratio 0.31072), repeats bitwise equal, memory within frozen limits
- **Final decision:** FP32 qualification PASS; OVERALL_PRIMITIVE_GATE PARTIAL then
- **Limitations:** Small primitive only; no BF16/model; telemetry PARTIAL
- **Reproduction instructions:** DO NOT REPLAY. CPU audit: python tools/audit_foundation_fp32_backward005_result.py (needs private cache seed for full check)

## FOUNDATION-BF16-001

- **Experiment ID:** FOUNDATION-BF16-001
- **Objective:** Authorized BF16 mixed-precision chunk-GDN qualification
- **Hypothesis:** Gate in protocol
- **Protocol:** experiments/FOUNDATION-BF16-001/PROTOCOL.md
- **Baseline:** Two FP64 oracles
- **Model configuration:** same shape; qkv BF16, gates+h0 FP32; chunk and recurrent
- **Seeds:** Fixture-based
- **Data provenance:** fixture_unit.pt, fixture_negative.pt
- **Software versions:** Python 3.12.13, torch 2.13.0+cu130, numpy 2.5.4 (requirements-lock.txt), triton 3.7.1, FLA 0.6.0 generic Triton (vetted wheel)
- **Hardware:** RTX 4050 Laptop 6141 MiB, SM89, driver 591.62, CUDA 13.0 (docs: infrastructure/ENVIRONMENT.md)
- **Compute budget:** Whole 118.134 s; peak additional allocated 268,652,544 B
- **Acceptance criteria:** Recurrent atol .004/rtol .03; chunk/state .015/.05; gradients 2e-5/.08 AND rel-L2 ≤ .08
- **Source commit:** freeze 2a752c8; review/launch 0a178d9; raw 73c6402; audit 8bc3367
- **Artifact hashes:** experiments/FOUNDATION-BF16-001/EXECUTION_MANIFEST.sha256 (= b1957afb0536fc9857bc46b7bd3226f6a5bbf25011d0efcf9151aeb5fe7aa5e0); results/foundation_bf16_001/run001/RAW_SHA256.json (39)
- **Actual results:** All 104 comparisons PASS (worst gradient allowance ratio 0.553); gradient repeats bitwise identical
- **Final decision:** BF16 PASS; OVERALL_PRIMITIVE_GATE GO within the small frozen configuration
- **Limitations:** Not models A/B; other head shapes/None state/lengths untested
- **Reproduction instructions:** DO NOT REPLAY. CPU audit: python tools/audit_foundation_bf16_001.py <run dir>

## FOUNDATION-MODEL-GATE004

- **Experiment ID:** FOUNDATION-MODEL-GATE004
- **Objective:** CPU design/integration of full A/B model gate
- **Hypothesis:** Model-level gate (never executed)
- **Protocol:** experiments/FOUNDATION-MODEL-GATE004/PROTOCOL.md
- **Baseline:** A (mandatory)
- **Model configuration:** A 69,744,640 / B 68,693,584 parameters; scale S; seed 40004
- **Seeds:** 40004 (weights)
- **Data provenance:** experiments/FOUNDATION-MODEL-GATE004/FIXTURES.json
- **Software versions:** Python 3.12.13, torch 2.13.0+cu130, numpy 2.5.4 (requirements-lock.txt)
- **Hardware:** CPU only; GPU not probed
- **Compute budget:** Proposed 2 GiB / 2400 s — NOT certified or authorized
- **Acceptance criteria:** Draft targets DRAFT_NOT_ACCEPTED_FOR_EXECUTION
- **Source commit:** freeze c1937285a75376dab4ee8af8a3b3d920d7aa3f3e; review/report ec1dc0f
- **Artifact hashes:** experiments/FOUNDATION-MODEL-GATE004/EXECUTION_MANIFEST.json (SHA256 6659ec1302ba3a303fcb176822792ea28ed95c29966e266118b17532d14e60e7); SOURCE_SHA256.json (359)
- **Actual results:** Tiny A/B CPU integration PASS; scale-S A short PASS; B full/token FP32 FAIL (36 elements, max abs 3.7550926e-5, rel-L2 1.4856091e-5); CPU BF16 B logits rel-L2 0.08744, selected b-gradient 0.34456
- **Final decision:** GO_DESIGN_ONLY / NO-GO_PRE_RUN
- **Limitations:** CPU only; unbounded JIT counts; no GPU permission requested
- **Reproduction instructions:** CPU tests: experiments/FOUNDATION-MODEL-GATE004/tests (model004 10, supervisor004 5, entrypoint004 7 passed when run separately)

## FOUNDATION-MODEL-PRECISION-UPSTREAM-001

- **Experiment ID:** FOUNDATION-MODEL-PRECISION-UPSTREAM-001
- **Objective:** CPU diagnosis of B's precision error and candidate precision islands
- **Hypothesis:** H1 finite-precision origin; H2 islands lower arithmetic error
- **Protocol:** research/experiments/FOUNDATION-MODEL-PRECISION-001/PROTOCOL.md; AMENDMENT_001.md
- **Baseline:** P0 (existing path, identical quantized weights)
- **Model configuration:** Policies P0–P8 in CONFIG.json; weight SHA256 A afb6d18e…, B bdd940f4…
- **Seeds:** 40004 (no new seed)
- **Data provenance:** Fixtures exploratory/confirmation_17/confirmation_33 (SHA256 in CONFIG.json)
- **Software versions:** Python 3.12.13, torch 2.13.0+cu130, numpy 2.5.4 (requirements-lock.txt)
- **Hardware:** CPU only, 2 threads
- **Compute budget:** Exploratory 1200 s, confirmation 300 s, diagnostic 300 s, ≤120 s/cell
- **Acceptance criteria:** Score = max(logit relL2/.05, max selected grad relL2/.15, |CE dev|/.02); research targets, not tolerances
- **Source commit:** preregistration f332d74 (committed). Outputs uncommitted at audit time
- **Artifact hashes:** source map research/experiments/FOUNDATION-MODEL-PRECISION-001/SOURCE_SHA256.json (11 files verified)
- **Actual results:** UNREVIEWED partial: exploratory run001 COMPLETED (271.78 s); best selected P8 score 1.3426 (targets not met); confirmation NOT_RUN. Details only in the uncommitted workspace (see CURRENT_STATE)
- **Final decision:** UNDER_INVESTIGATION — no decision
- **Limitations:** Protocol deviation recorded (overlapping stages); not independently reviewed; GPU readiness cannot be PASS from this study
- **Reproduction instructions:** Do not run network fetchers; CPU runner tools/run_model_precision001.py exists — execution belongs to GEN-003
