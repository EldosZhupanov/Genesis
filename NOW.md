# Current state — 2026-11-17

Active owner task EXP-002: qualify existing Transformer learning. Branch research/exp-002-baseline-learning from clean69e1f8e. No push; no hybrid/multi-seed training.

Read experiments/EXP-002/PROTOCOL.md and README.md, research/baseline_learning_diagnosis.md. New src/genesis/{baseline_tasks,baseline_learning}.py reuse unchanged EXP-001 model and token IDs.

Pre-run:67 tests PASS (41.75s), including24 new focused tests. Independent reviewer PASS after correcting failed-job status propagation, validation integrity and verdict auditing. No research training yet; source/config freeze precedes data preparation.

Next: freeze -> procedural final-test/data commitment -> tiny16 >=99% plus paired query dependence -> bounded one-factor calibration -> selection commit -> fresh training -> checkpoint commit -> sealed final evaluation and CPU audit. Budgets90/360/120/60s, init42 only, allocated cap2GiB. Tiny failure blocks progression. Preserve all negatives, do not extend conditions after outcomes.

EXP-001 remains immutable: evaluatedb5a106b, rawf05cf81,70 protected file hashes in EXP-002/PROTECTED.json. Old pilot3/1/4/0 of304 did not learn useful recall; all1216 CPU answers replayed. Old handoff/RESULT under EXP-001 for history. No Ising Engine changes.
