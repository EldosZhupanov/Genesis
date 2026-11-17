# EXP-003-Q1 — final design review

2026-11-17, base c85c194; no neural work in this gate.

**DESIGN VERIFIED.** Original graph/data instrument rerun to a new directory:
`/tmp/q1-learning-design-f57w1qc8/replay`. Its design.json is byte-identical to
results/EXP-003/design_001/design.json, SHA256
`9bb863bd7e57e949750d5d7b1cd63b88bd10455a453c8f645c71bfc3e64c6507`.
Compute interval 3.185709577 seconds. Independent read-only agent repeated it at
`/tmp/q1-review-preflight-Jhvflc/replay`, same hash (2.722758304 seconds).

The unchanged instrument checks exact VF2 nonisomorphism, both degree vectors,
all token-by-position/label histograms, oracle labels, exact-input train/validation
disjointness, training support, eight common-held nonedges, ten whole-replicate
relabelings and equal declared operation budgets. Both replays passed. All197
protected historical files retain their recorded hashes. No design gate weakened.

Replay (choose a new output path):

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
  experiments/EXP-003/graph_design.py --output /tmp/q1-new-design-replay
```

Fresh learning data will use new seeds and a fixed whole-replicate renaming.
Previous evaluation fixtures remain development data. This gate establishes
data-design feasibility, not learned efficacy or isolated spectral causality.
