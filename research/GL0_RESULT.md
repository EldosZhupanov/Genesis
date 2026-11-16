# GL0: instrument qualified; memory hypothesis not evaluated adequately

Date: 2026-11-16. Evaluated commit `828b3d3`; evidence commit `f30f002`.
Status: **technical PASS; architecture advantage INCONCLUSIVE**.

All four models ran on RTX4050 Laptop (6141MiB), PyTorch2.13.0+cu130,
CUDA13.0, driver591.62, Python3.12.13, WSL2 Linux6.6.114.1.
18 tests passed. Twelve runs completed with no failed records and no stderr.
Outer process wall time:37.902s; exit0, limit1000s. Each model saw128 training
examples / 4096 tokens, then eight held-apart development examples per length.
These are intentionally tiny engineering fixtures, not an adequate training budget.

Mean accuracy (%) across seeds101/102/103; each entry has only24 predictions,
with the SAME eight examples reused across seeds and corresponding facts across
lengths. They are not24 independent data draws or a new holdout per length.

| Model | Parameters | 128 | 256 | 512 | 1024 | 2048 | Max allocated MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Transformer | 22376 | 0 | 0 | 0 | 4.17 | 4.17 | 661.08 |
| GRU | 19760 | 4.17 | 4.17 | 4.17 | 4.17 | 4.17 | 96.88 |
| SelectiveSSM reference | 20536 | 4.17 | 4.17 | 4.17 | 4.17 | 4.17 | 77.40 |
| HGM | 18992 | 4.17 | 8.33 | 8.33 | 0 | 4.17 | 695.76 |

Chance is3.125%. No significance, equivalence or superiority inference is made.
The table does not establish generalized recall for any model. A dictionary
solves the structured task exactly without training; that oracle checks labels.
Fitting four fixed examples in unit tests only verifies optimization plumbing.

CUDA peaks cover model+optimizer and the entire run across all lengths; they
are not per-length inference requirements. Equal data/steps and approximate
parameter matching do NOT equalize FLOPs or wall time. Dense local-attention
masks and the Python SSM recurrence prohibit architecture-efficiency claims.
The HGM gate blends two computed branches; it does not selectively skip them.

## Verification and provenance

- `python -m genesis_lab.analyze results/gl0_smoke`: PASS,12 complete,0 failed;
  independently parses task labels and recomputes stored metrics and hashes.
- `python tools/replay_checkpoints.py results/gl0_smoke --device cuda`: PASS,
  12 saved models,480 identical predictions. This reuses the model code and is
  NOT an independent neural implementation or a repeated training experiment.
- Independent read-only agent review `/root/ca003_reviewer`: PASS for the narrow
  technical claim; reran the audit and18 tests. It is agent review, not external
  human replication. Pre-run review was `/root/atoms_reviewer`; that agent later
  encountered a service usage limit, so final review used the separate reviewer.
- `hashes.json` covers26 original core artifacts including checkpoints.
  `verification_hashes.json` separately covers the six later process/verification
  artifacts and replay script. The latter is explicitly post-observation.
- Source/config/protocol were committed before execution. Replay tooling was
  added afterward in `fbe6429`, without changing frozen implementation or metrics.

## Decision

Keep the laboratory. Do not scale up, announce a novel architecture or choose a
winning model from this result. First qualify that the attention baseline learns
fresh associations at the training length under a separate frozen budget, with
a shuffled-query control. Only then compare memory retention and a separately
trained fixed-gate HGM control. GL0 exposed data remain development data.

No background training, publication, remote push or weekly automation was created.
