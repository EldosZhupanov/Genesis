# EXP-003-Q1 — bounded learning pilot

This continues the immutable design-only stage. New prospective protocol:
[PROTOCOL_FROZEN.md](PROTOCOL_FROZEN.md); design closure:
[FINAL_DESIGN_REVIEW.md](FINAL_DESIGN_REVIEW.md). Existing model and graph/data
instrument unchanged. Do not use old exposed evaluation for model selection.

```bash
# CPU correctness tests, excluding historical optimizer experiments outside this task
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q \
  -k 'not test_small_batch_can_be_fitted and not test_runner_persistence_timeout_and_no_overwrite'
# Independent procedural corpus reproduction, NEW output path required
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
  experiments/EXP-003/learning_pilot.py prepare --output /tmp/q1-prospective-replay
# Authorized one-seed GPU run only after source/config/seal freeze and review
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
  experiments/EXP-003/learning_pilot.py run \
  --data results/EXP-003/prospective_001 --output results/EXP-003/learning_001
```

The last command performs30 no-update timing steps, resource gate,536-step
qualification and, only if passed,900 paired steps/arm plus evaluations. Hard
parent cap600seconds includes all GPU phases. It refuses an existing output path.
No automatic restart or altered budget. Check RESULT.json plus WATCHDOG.json;
only COMPLETED with900/900, passed ID, frozen hashes and verified predictions is
a completed pair. Partial checkpoints include actual completed_steps. Old result
paths are never resumed/rewritten. The procedural test seal is recorded before
optimization and opened by models only after both fixed checkpoints are hashed.

Read the uncertainty scope: one trained pair cannot establish a robust training-
population effect. Conditional test-noise bounds do not replace additional model
replications. No speed claim or scientific novelty is inferred from this pilot.
