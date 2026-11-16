# GENESIS EXP-001 — Builder Handoff

## 1. Objective

Mode B, capability: four correct small decoders, multi-query recall, a bounded
matched-data seed42 pilot, saved evidence/replay. Success is an instrument, not
a preferred architecture winner. No auto multi-seed/full training/push.
[Protocol](PILOT_PROTOCOL.md), [intake](BUILDER_INTAKE.md), [result](RESULT.md).

## 2. Strongest Claims

- C1: reference models implement tested causal/recurrent contracts and save
  replayable answers. SUPPORTED within tested inputs/precision by43 tests and
  1216/1216 CPU checkpoint predictions.
- C2: this100-step pilot scored3/1/4/0 out of304; no useful recall learning or
  hybrid advantage demonstrated. SUPPORTED by raw/independent parser counts.
- C3: recurrent persistent storage is bounded at measured T128/512/2048.
  SUPPORTED for these inputs, not total VRAM, sufficient memory capacity or
  optimized-cache superiority. No theorem or architecture novelty claimed.

## 3. Canonical Implementation

src/genesis/{transformer,delta_memory,gated_delta,hybrid,memory_models}.py define
mixers, pure update and MemoryLM/Cache. data_mqar.py generates;
experiment_metrics.py independently parses labels without generator imports.
memory_experiment.py is the only new train/eval/timing loop, called by run.py.
EXP-001/evaluate.py audits/replays. Existing genesis_lab/ GL0 and legacy
exp001_models.py/single-query task remain for old evidence, not the new MQAR CLI.

## 4. Architecture Decisions

[DEC-002](../../decisions/DEC-002-mqar-canonical-bench.md): shared residual
scaffold, width192/layers2, FFN parameter matching, reference scans, explicit
cache and one core. Alternatives: exact dictionary or learned Transformer alone.
Trade-offs: different FFN capacities; sequential scan; dense local mask.
Stop quality claims if trained simple control is missing or explains the gain.

## 5. Invariants

Tests in EXP-001/tests/test_memory.py enforce: delta equality to independent
rectangular float64 matrix expression; overwrite/preservation with orthogonal
keys at alpha=beta=1; finite state/backprop without output clipping; causal
full/chunk/token equivalence with conv/RoPE/KV; four distinct query keys,
forced overwrite/no answer suffix, oracle/distance checks, impossible-cell
rejection, disjoint content, train/save/replay/timeout and no output overwrite.
Runner saves all final checkpoints before test. Sigmoid gates/normalized keys
enforced in modules. Failures are retained, not rescued under the same ID.

## 6. Test Evidence

Pre-freeze `.venv/bin/python -m pytest -q`: **43 passed in39.12s** =18 old GL0,
9 old EXP,16 new benchmark tests including CPU/CUDA. `git diff --check` PASS.
[PREFLIGHT](PREFLIGHT.json). Python3.12.13, PyTorch2.13.0+cu130/CUDA13.0,
RTX4050 Laptop6GiB. No hosted CI claim. CUDA/CPU invariant comparisons use
tolerance; saved checkpoint argmax replay matched exactly.

## 7. Empirical Evidence

[Manifest](../../results/EXP-001/raw_manifest.json):40 files including8
checkpoints, metadata/configs, corpus, answers/losses/timings/lesions/logs and
audits. Raw directories results/EXP-001/{calibration_001,pilot_001}.
Calibration complete24.700s; pilot complete580.570s <720s, all4 models.
Each:100 steps/51,200 tokens/1,600 train queries; same76 test sequences/304
answers. Correct3/1/4/0; all0/76 sequence EM and0/38 overwritten-key correct.
Single seed cannot estimate initialization variance or rank architectures.
Train seconds4.342/85.012/88.777/98.772 exclude recorded validation; parent
wall includes setup/saving/evaluation. No compute-matching inference.

```bash
.venv/bin/python experiments/EXP-001/evaluate.py results/EXP-001/pilot_001 --replay-device cpu
```

Saved CPU audit PASS1216/1216,72.576s. Model/aggregator shared; labels parsed
separately. Read-only agent independently used a stdlib grammar/counts/hash
check. This is not external implementation replication/peer review. Timing3
repeats after1 warmup is diagnostic. Full metrics/strata in result.json.

## 8. Assumptions

Procedural grammar, uniform fresh values, no external memory/language corpus,
finite float32 state, isolated examples; values may collide. Same input order
and token/step budget, different FFN widths/FLOPs. Software memory counters are
not board memory/energy. Owner authorized local commits/pilot, no publication.
Laptop clocks/load can vary. No upstream source copied into new modules.

## 9. Known Weaknesses

No useful recall learning; optimization/task learnability unresolved, not an
information-theory diagnosis. One seed, tiny val/test cells, exposed test,
no natural-language task; training onlyT128. Sequential scans not optimized
GDN, dense local mask not sparse kernel. Zero-accuracy lesions are uninformative.

Transformer prefill V view retains QKV storage:12MiB@2048 vs compact K+V floor
6MiB (not measured optimized baseline); after8 decode steps actual6,316,032
bytes. No memory-superiority coefficient. Frozen source/results not patched or
rerun to hide this. Future version must fix before memory claims.

Scientific audit has additive section7; [CORRECTION_001](CORRECTION_001.md)
narrows frozen protocol's unchanged-files sentence. Previous bodies/results
retained. One compound NotebookLM text saved; live notebook not accessed.
Withdrawn Impossibility Triangle is not a valid theoretical foundation.

## 10. Simplest Plausible Alternative

Exact dictionary solves the grammar: oracle304/304. First-write87.5%,
recent-write-value14.474%; not learned/timed neural baselines. Chance and
insufficient training explain observed neural differences; SDPA versus Python
launches explains much throughput difference. No hybrid gain needs explaining.

## 11. Suggested Kill-Tests

Cheapest first; these are not permission for expensive new runs:

1. Corrupt a saved label/answer/source in isolated fixtures; audit must reject.
2. Compare cache storage/logical tensor bytes: already refutes that12MiB is
   intrinsic attention cost; disclosed above.
3. Tiny overfit/causal query substitution on fresh baseline-only data. Failure
   blocks architecture-quality comparisons, not all memory research.
4. Only after trained controls: fresh data/additional seeds and matched measured
   cost; check if hybrid contributes beyond static branches. Preserve any loss.

## 12. Freeze Point

- Branch research/exp-001-memory; snapshot119c093; external backup in intake.
- Evaluated commit b5a106be66b6c49482d5fafe8fbb2ef810fdb3e6.
- Results commit f05cf81726ff1bba1b13a21bfd03ed6201fbea11.
- Config configs/pilot_seed42.json; canonical SHA256
  11219877d215fe9f48ed021c5771546b53b74db8cdcd6aa8bdb7bf0d68e19b53.
- Calibration configs/calibration.json; canonical SHA256
  5a7d7f9dcc7284f3116826853c3cdf818323d5a1766f52b1dbc1493db51aea23.
- Pilot init42/data120001, train/validation/test SHA namespaces; calibration
  init7/data120007, smoke only. No calibration weight transfer. Exact sample
  hashes in corpus.json. Pilot test now exposed.
- Canonical implementation/analysis/tests: sections3/5/6/7; all13 evaluated
  source hashes/config/environment in metadata.json. Claims C1–C3; raw manifest
  section7; weaknesses section9. New output ID for repeats, no overwrite.
- Later editorial commits do not change frozen algorithms/outcomes. Commands
  in README; unavailable independent external replication explicitly absent.

**READY FOR FALSIFICATION of the bounded engineering capability.** NO GO for
architecture advantage/publication/automatic scaling. No push performed.
