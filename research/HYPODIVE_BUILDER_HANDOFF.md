# HYPODIVE Builder Handoff — GENESIS LAB 0

## 1. Objective

Mode B capability: a small reproducible neural-memory laboratory on the user's
single laptop GPU. Success is four runnable models, meaningful invariant tests,
bounded paired smoke, retained outcomes and auditable metrics. A new model family,
speed advantage, large language model and custom GPU kernels are non-goals now.

## 2. Strongest Claims

- C1 SUPPORTED (engineering): four canonical implementations pass causal/state/
  gradient/optimizer tests and execute through length2048. Evidence:18 tests,
  results/gl0_smoke, evaluated828b3d3.
- C2 REPRODUCED (artifact consistency only): twelve saved weight files reproduce
  all480 stored argmax predictions. Evidence:checkpoint_replay.json. This does
  not independently validate the shared model equations or training determinism.
- Memory superiority, novelty and compute savings: NOT ESTABLISHED. No claim
  promotion from near-chance tiny-fixture accuracy.

## 3. Canonical Implementation

genesis_lab/data.py → seeded generator and separate grammar oracle;
models.py → RecallModel, AttentionBlock, GRUBlock, SelectiveSSMBlock, HGMBlock;
run.py → CLI, matching, training, final-weight evaluation and evidence;
analyze.py → label/metric/source-hash audit;
tools/replay_checkpoints.py → fresh model loading and prediction verification.
No legacy implementations or Ising runtime dependency.

## 4. Architecture Decisions

One PyTorch implementation, JSON artifacts and tiny retained checkpoints instead
of early Rust/CUDA/database layers. Implement SelectiveSSM transparently rather
than label it Mamba-2. Both HGM branches run; local attention uses a dense mask.
Replace reference kernels only after a measured bottleneck, with new timing
qualification. See PRIOR_ART.md: memory+attention+gating is already established.

## 5. Invariants

Fresh random bindings/no answer leakage → data.sample/oracle → generator tests.
Paired facts/query across lengths → query sampled before noise → length test.
Causal prefixes and reset state → models.encode → four family tests.
All parameters participate → gradient checks and actual parameter matching.
No uncommitted source run → run.main → unfrozen-source regression.
No evidence overwrite → exclusive output directory and checkpoint file creation.
No silent artifact mutation → hashes and audit corruption regression.

## 6. Test Evidence

`.venv/bin/python -m pytest -q`:18 passed (local16.14s; independently rerun).
`git diff --check`: clean. CUDA run exit0; no failed records or stderr.
Python3.12.13, PyTorch2.13.0+cu130, CUDA13.0, RTX4050 Laptop6141MiB,
driver591.62, WSL2 Linux6.6.114.1. requirements-lock.txt fixes installed packages.
No CPU/GPU cross-hardware reproducibility, full Mamba reproduction or repeated
training-determinism experiment. No Ising source changes; Cargo gates inapplicable.

## 7. Empirical Evidence

Run results/gl0_smoke:12 runs,3 initialization seeds,5 evaluation lengths.
Process elapsed37.902s; configured internal900s / external1000s cap.
`python -m genesis_lab.analyze results/gl0_smoke`:PASS.
`python tools/replay_checkpoints.py results/gl0_smoke --device cuda`:PASS.
Full table/limits:GL0_RESULT.md. Accuracy0–8.33%; chance3.125%; insufficient
samples/training for superiority inference. All models, including weak outcomes,
retained. Same data across seeds is pairing, not independent corpus replication.

## 8. Assumptions

Categorical synthetic single-query recall, unique keys, disjoint noise tokens,
fresh hidden state per example. A dictionary is an exact task oracle. Evaluation
asks extrapolation from train length32 to128–2048; training-length generalization
was not measured. GPU timing is implementation-specific, unoptimized and unequal
compute. No claim of economic usefulness of this synthetic task by itself.

## 9. Known Weaknesses

Only128 training examples/model;8 eval examples/length;20k-ish parameters;15%
matching tolerance. No MQAR, overwrite/interleaved-write evaluation, learned
compute routing, persistent streaming API, pretrained model or test-time weight
updates. Inference ablation hooks do not replace separately trained controls.
All GL0 observations are exposed development data. Final review is separate-agent
review, not independent external laboratory replication. No weekly job or remote.

## 10. Simplest Plausible Alternative

A dictionary solves this input grammar exactly. Within trainable models, ordinary
attention is the key control. Apparent HGM differences can reflect sampling noise,
different inductive bias/width/optimization, or insufficient training. There is
currently no measured gain needing a novel explanation.

## 11. Suggested Kill-Tests

First: fresh-binding training-length test plus shuffled-query control. If a strong
attention baseline cannot learn or shuffling queries leaves accuracy unchanged,
do not interpret long-context scores as memory improvements. Then separately
train fixed-gate HGM; equal performance would reject a claimed gate contribution.
Only after those checks measure total cost including both branches and dense masks.
No such confirmatory experiment has been run or silently preregistered here.

## 12. Freeze Point

- Repository:/home/eldos/genesis_lab; branch:main; no remote configured.
- Evaluated code/config/analysis/protocol commit:828b3d3.
- Post-run checkpoint replay implementation:fbe6429.
- Raw and derived results commit:f30f002.
- Config:configs/smoke.json; exact SHA256 and source hashes:results/gl0_smoke/metadata.json.
- Seeds:101,102,103; data44001; streams train/smoke_eval; no confirmatory holdout.
- Raw manifests:results/gl0_smoke/hashes.json (26 core files),
  verification_hashes.json (later artifacts; post-observation).
- Reproduce from a clean checkout using a NEW output directory:
  `timeout --kill-after=5 1000 .venv/bin/python -m genesis_lab.run --config configs/smoke.json --out results/reproduction --device cuda`.
- Claims:C1,C2 only, with weaknesses above; draft1M pilot is NOT executed.
- Independent final read-only review: /root/ca003_reviewer, technical PASS;
  documented condition to update NOW fulfilled by this handoff commit.

Treat the strongest claims as falsifiable hypotheses. Do not defend them. Find
the cheapest decisive kill-test first. Frozen GL0 records must not be rewritten.
