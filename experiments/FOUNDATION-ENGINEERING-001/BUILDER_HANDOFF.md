# HYPODIVE Builder Handoff — foundation engineering001

## 1. Objective

Mode C: implement and qualify scale-S A-GQA versus B(3GDN:1globalGQA,denseFFN)
without learning. Required correctness before GPU timings,aggregate600s GPU-worker
budget,no old artifacts changed,no push. Objective was engineering readiness,
not proving B better. Final outcome **NOT READY for optimized use / NO-GO at intake**.

## 2. Strongest Claims

- C1,engineering/measured: one canonical A/B implementation has tested small-model
  CPU recurrence,causality,streaming,state/reset/padding and gradient behavior.
  Evidence110PASS/10excluded in preflight; not GPU or large-shape correctness.
- C2,analytical+meta-verified: A/B count69,744,640/68,693,584 with declared formulas.
  Cache payload formulas agree with source; not measured peak GPU allocation.
- C3,negative observation: run002 hit freeCUDAmemory<5120MiB before FLA/model tests;
  no optimized readiness/performance claim can be made. Exact bytes are missing.

## 3. Canonical Implementation

`src/genesis/foundation.py`: FoundationConfig,FoundationLM,FoundationState,GQA,GDN,
RMSNorm,SwiGLU,ByteTokenizer. `src/genesis/foundation_gdn.py`: direct recurrence,
independent triangular oracle,explicit delayed FLA adapter. Caller is
`tools/foundation_gate_gpu.py`,launched only by `tools/foundation_gate_watch.py`.
Pinned wheel intake `tools/prepare_foundation_deps.py`; deterministic record
analysis `tools/analyze_foundation_gate.py`. Frozen earlier EXP classes/callers
are not migrated or replaced; no competing new foundation implementation exists.

## 4. Architecture Decisions

Prior [foundation decision](../../research/FOUNDATION_DECISION.md) is retained.
This integration chooses known components and explicit functional state for
auditable semantics. Global GQA retains O(T)KV; GDN uses key-by-value FP32 state
and beta in(0,2),external normalization. Functional KV copies cost time/memory
and must stay in timing. Optional new kernels/MoE/controllers deferred. Kill rule:
failure of readiness,math,stability,memory or deadline prevents engineering GO.
Independent CPU scan/chunk are oracles,not fast GPU fallbacks.

## 5. Invariants

Recurrence/output/state and all six gradient paths → two independent mathematical
forms → `tests/test_foundation_engineering.py`. Causality,full/token/chunk,padding,
reset,persistence/config identity,finite gradients → same tests. Exact counts →
meta shapes versus prior independent calculator. CLI parser contract →
`tests/test_foundation_entrypoints.py`. Hard deadline including SIGTERM-ignore
case → `tests/test_foundation_watchdog.py`. Missing/negative rows never imply GO
→ `tests/test_foundation_gate_analysis.py`. Old evidence →386-file PROTECTED.json.

## 6. Test Evidence

CPU regression before repaired freeze:110PASS,10deselected,30.36s. Exact command
in results README. Deselected old optimization/CUDA cases are outside this bounded
CPU qualification. Selected new cases24PASS5.68s; final AST/py_compile passed.
Independent amendment reviewer5CLI/watchdog cases PASS0.76s,386protected hashes PASS.
Historical pre-run review missed a parser defect; retained run001 and new CLI
regressions document that failure. GPU tests:0 numerical comparisons,not PASS.

## 7. Empirical Evidence

Raw `results/foundation_engineering_001/run001` and `run002` are retained.
Analysis command `tools/analyze_foundation_gate.py .../run002` yields internal
consistency PASS but engineering NO-GO. Zero paired timing cells or optimizer
diagnostics; no statistical uncertainty estimate for model performance exists.
Parent totals6.775760917s; no hardkill. Telemetry and post-run observation retained,
but not enough to determine CUDA intake memory magnitude/cause.

## 8. Assumptions

Synthetic IDs test mechanics only. Byte codec is not a trained32k tokenizer.
CPU small-shape invariants do not imply SM89 kernel compatibility or BF16 accuracy.
Official package lower bounds and static source are necessary,not sufficient.
CUDA free-memory readiness is a declared safety contract,not a proof of minimum
model memory. Native framework/driver allocations are outside torch's allocator
cap. No quality or energy claim was authorized or measured.

## 9. Known Weaknesses

Exact CUDA free/total bytes were not saved before failing. Raw REFERENCE_ONLY is
an overly broad pre-backend classifier. No actual FLA import,JIT,SDPA GPU test,
S-model forward,4096 stability run or GPU gradient/latency/memory measurement.
One selected model-parameter finite difference is not a complete numerical Jacobian.
Functional cache cannot reclaim reset/padding slots; no asynchronous in-call
document resets. BF16 tolerance assumptions remain untested. No model trained.

## 10. Simplest Plausible Alternative

A remains the mandatory simple optimized-GQA baseline. There is no apparent
performance gain to explain. A failed conservative readiness threshold or CUDA
initialization allocation could explain the stop without model infeasibility;
the current evidence cannot select a cause. No extra architectural modules help
resolve this observation.

## 11. Suggested Kill-Tests

Cheapest first: replay CPU invariants/counts and verify raw/source/protection
hashes,without CUDA. A new separately bounded memory diagnostic should persist
exact bytes and isolate initialization stages; inconsistent API observations
would refute a simple known-overhead explanation. Only after a justified new
freeze run one optimized GDN primitive with nonzero state/gradients; a tolerance
violation refutes readiness. Complete-model token/chunk mismatch or unstable
paired measurements also kills engineering GO. No new GPU execution is directed
or authorized by this handoff.

## 12. Freeze Point

Branch research/foundation-engineering-gate-001. Original source/protocol511d570;
run001resultsd12af8d; repaired evaluated sourcef93b7ce; run002raw/analysisf648e6e.
Config/seeds12001..12005: CONFIG.json and each raw metadata.json. Dependency
URLs/SHA in DEPENDENCIES_INTAKE.json; exact environment and limitations in results
README/report. Canonical implementation and claim IDs C1..C3 above. Raw hashes
in results `analysis001/RAW_SHA256.json`; explicit package manifest at
`results/foundation_engineering_001/EVIDENCE_MANIFEST.json`. CPU replay command,
GPU stop and future replay boundary are in results README. Independent reviewer
record is results `FINAL_REVIEW.json`. This final handoff commit may differ from
evaluated/raw commits; it changes no evaluated mathematical object or raw output.
Integrity manifest is post-result integrity evidence,not historical registration.
