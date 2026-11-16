# EXP-002 Builder handoff

## 1. Objective

Qualify whether the existing Transformer learns key-dependent recall. Mode B:
bounded empirical qualification, not a new architecture. Preserve EXP-001;
one initialization42, no hybrids, no multi-seed/full training, no push.
Registered criteria: tiny>=99%; final primary>=90%, paired-query>=90%,
primary minus training-constant>=.5. Full robustness is a separate all-strata gate.

## 2. Strongest Claims

C1, engineering: unchanged Transformer can memorize tiny16 and distinguish
same-context query keys. PASS16/16 at20steps; this alone is not generalization.

C2, bounded empirical: it learns restricted seen-binding K4/V4,T32,A2/A4 recall
on fresh contexts. Registered primary256/256 and64/64 both-correct query pairs;
constant57/256. PASS for this run, not across initializations.

C3, negative empirical: a compositional lookup/update rule is not qualified.
All-strata gate FAIL; post-hoc raw partitions show0/78 held-out queried bindings
and17/64 overwritten-key answers. No architecture superiority claim.

## 3. Canonical Implementation

`src/genesis/baseline_tasks.py`: fixed data, interventions and split construction.
`src/genesis/baseline_learning.py`: budgeted phases, exposure accounting and seal guard.
`experiments/EXP-002/run.py` calls that runner. It reuses unchanged
`src/genesis/memory_models.py`, `transformer.py`, and the existing grammar oracle.
`experiments/EXP-002/audit.py` independently reparses saved data and replays weights.
`scripts/exp002_controls.py` is explicitly post-hoc descriptive analysis only.
EXP-001/GL0 remain historical, immutable implementations/results; no migration.

## 4. Architecture Decisions

Do not change the model to obtain qualification. Make data and training adequate
first; preserve the same275-way output. Use same-position query-key supervision,
not next-token LM shifting. Small alphabets are a disclosed restriction.
Store synthetic raw JSON/checkpoints locally; no new services or kernels.
Frozen source/config, then data seal, selection, fresh weights, final scoring.
Do not rescue censored arms or alter thresholds after outcomes.

## 5. Invariants

Query position sees its own key and earlier WRITE, never the answer/future:
loss-mask tests, explicit causal/RoPE references and query perturbation tests.
Independent serialized parser must reproduce every query label/distance/overwrite.
Tiny contexts are paired, values balanced; constant/key-only cannot pass all pairs.
Actual labels are reconstructed from recorded batch indices, not the whole pool.
Content hashes separate development and final; procedural seal requires selection
and weights committed byte-for-byte before first final evaluation.
70 protected EXP-001 files must retain hashes; no phase output overwrite.
FAILED training/control phases block continuation; negative fixtures test this.

## 6. Test Evidence

`.venv/bin/python -m pytest -q`:67 PASS,41.75s before algorithm freeze,
including24 EXP-002 tests and CPU/CUDA smoke. No frozen model/source changed later.
Post-hoc partition conservation and a synthetic correct/incorrect-query fixture
PASS (command, input and output retained in `POSTHOC_CHECK.json`); an independent
reviewer also recomputed these partitions from raw tokens.
`git diff --check` passed at each freeze. Final documentation review PASS is recorded
separately in `FINAL_REVIEW.json`.

## 7. Empirical Evidence

`results/EXP-002/run001/`: tiny16/16,9 completed calibration arms, one interrupted
arm, selection, fresh checkpoint,640 final rows/1280 answers and all failures.
Tiny2.122516s; fresh phase34.393125s, train33.643081s excluding validation,
peak allocated99.106MiB/reserved112MiB. Final evaluation0.988111s.
All final900/1280; C2 and C3 are deliberately different scopes.

Frozen audit PASS, independently parsed1280 labels and replayed1280/1280 CPU
argmax predictions,4.903481s. Separate read-only agent verified grammar/counts,
actual32000 label exposures, source/data/checkpoint hashes and commit chronology.
Controls share primary contexts; no statistical independence or uncertainty claim.

```bash
.venv/bin/python experiments/EXP-002/audit.py results/EXP-002/run001 --stage final --replay-cpu
.venv/bin/python scripts/exp002_controls.py results/EXP-002/run001/final/predictions.json
```

## 8. Assumptions

Synthetic token grammar and latest-write-wins define truth; dictionary is an exact
oracle, not a learned competitor. Finite measured alphabets and contexts, one seed,
float32 deterministic PyTorch on this GPU. Exact-content non-overlap does not
imply unseen binding types; those have a separate intentionally excluded stratum.
Seal is procedural with known generator/seed, not cryptographic blindness.

## 9. Known Weaknesses

Calibration outer365s timeout exit124 interrupted values arm before result save;
only history through800 persists, exact executed steps/wall unknown. Frozen
metadata remains incomplete. Selection recovered by the same preregistered rule
from9 COMPLETE records, separately audited; see INCIDENT_001. No retry/extension.
Future graceful persistence needs a new implementation version, not an edit here.

No compositional binding or robust overwrite; no128/128,T128 qualification.
No multi-seed variance; no single cause isolated for the old EXP-001 failure.
No optimized-kernel/performance comparison; known old KV overretention remains.
Final test is consumed. Audit/review is an independent agent context, not human
peer review; post-hoc partitions are not preregistered primary endpoints.

## 10. Simplest Plausible Alternative

A dictionary solves all1280 labels exactly. The neural primary result can be
explained by learning a small set of seen bindings with context-dependent
disambiguation, rather than a general copy algorithm. C3 directly supports
this simpler explanation. Changed data/training conditions are a plausible
explanation for success relative to the old pilot; no single factor was isolated.

## 11. Suggested Kill-Tests

Cheapest first: replay saved weights and independently parse every raw label;
disagreement would defeat reproducibility. Already PASS on this CPU.
Partition only the held-out binding/changed overwrite queries; these already
kill the broad general-recall interpretation, without further training.
Further claims need a new untouched split and an explicitly prospective test of
counterfactual training, before hybrids or scaling. Do not retune on run001 final.

## 12. Freeze Point

- Branch: `research/exp-002-baseline-learning`, from clean69e1f8e.
- Algorithm/config/analysis: `5e2738ba8a85783a5fc2d3f203147fb6318ceb85`.
- Data/seal: `19c920627e7ea55dfcbc9a9b9e9584d0fadc1dce`.
- Selection: `d979cc50a5e53e2950e4925a8cf0c53a3bbf0e87`.
- Weights before final access: `fc8f54a6028215843530065964aae5a2a3d94fca`.
- Raw final results: `c612de0`; reports are a later commit, not a new algorithm.
- Config: `experiments/EXP-002/config.json`; seed22001 tiny,23001 calibration,
  24001 fresh,25001 final,42 initialization,314159 batch draws.
- Sources/hashes/environment: phase metadata, `PROTECTED.json`, raw manifest.
- Checkpoint SHA256: `ba1c899ec47644a929b974ebffdb6138803711318b352b7ec93f44aeeb14ef0c`.
- Seal SHA256: `0089b5daaab948970453d758428ff822c886925b20a82c12082b1079fd11aec3`.
- Canonical implementation/claims/raw/analysis/tests: sections2,3,6,7 above.
- Manifest: `results/EXP-002/raw_manifest.json`; hashes establish integrity only.
- Python3.12.13,torch2.13.0+cu130,CUDA13,RTX4050 Laptop6141MiB,driver591.62,
  float32,TF32off,deterministic,CPUthreads2; commands in execution_record.json.
- Builder verdict: **READY FOR FALSIFICATION**, for C1/C2 and negative C3 only.
  This does not authorize publication, scaling, new training or a superiority claim.
