# EXP-003-Q1 learning001 — retained GPU evidence

Instrument/config/protocol/data frozen in commit8650fa1 before CUDA work.
See experiments/EXP-003/PROTOCOL_FROZEN.md and LEARNING_README.md. One authorized
CUDA process: resource gate,536-step qualification,900paired steps per arm and
fixed-checkpoint evaluations. No sweep/retry/additional seed. Original raw files
are retained verbatim, including empty stdout/stderr and errors=[] in RESULT.

Replay training ONLY within a newly authorized budget, using a new output path:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
  experiments/EXP-003/learning_pilot.py run \
  --data results/EXP-003/prospective_001 --output /tmp/q1-new-learning-replay
```

CPU-only checkpoint/prediction/metric audit, no training or GPU:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 120s .venv/bin/python \
  experiments/EXP-003/audit_learning.py \
  --data results/EXP-003/prospective_001 --run results/EXP-003/learning_001 \
  --output /tmp/q1-new-cpu-audit
```

metadata.json records exact committed source hashes, device and config. Its
git_dirty=true comes from creation of this new untracked output directory; all
executed source bytes are verified against GitHEAD before training. The parent
wall clock102.011167986s includes worker imports/startup, calibration, qualification,
both arms/evaluations/serialization; worker clock100.405353932s starts at parent
spawn, before torch import. Parent adds waiting/reaping overhead. Both<600seconds.
Final test opening recorded only after the two fixed checkpoint hashes existed.
Data are now consumed, not a future sealed holdout.
