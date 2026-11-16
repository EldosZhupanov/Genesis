# EXP-002-BASELINE-LEARNING-001 — prospective protocol

## Question, hypotheses, boundaries

Does the unchanged EXP-001 Transformer learn query-dependent recall under an
easier, adequately supervised regime? No new architecture or novelty claim.
H1: fixed tiny training set reaches>=99% and answers both different-value
queries with identical context. H2: on a sealed fresh test, primary recall>=90%
and paired query-counterfactual both-correct>=90%. These are descriptive
engineering thresholds, not significance tests. One initialization42; no
multi-seed inference. User scope overrides the methodology skill's multi-seed
default: there is no stochastic solver superiority comparison in this task.

No EXP-001 files/sources/results are edited. Protected SHA inventory accompanies
this protocol. Model exactly unchanged: vocab275,width192,layers2,heads4,
FFN608,1,101,888 parameters. No KV storage optimization in this question.
Source/config/analysis/test freeze and independent review before training.

## Diagnostics and data semantics

Token IDs unchanged: WRITE1, QUERY2, keys3..130, values131..258, noise259..274.
Answer is classified at the current query-KEY position, which causally sees
the key and preceding writes. No next-token shift, answer-token input or loss
on noise/write/query-marker positions. Full-vocabulary CE, not value-only head.
Independent existing grammar parser verifies targets/overwrite/distance.
Tests compare RoPE and causal attention to explicit calculations, loss/grad
mask to query-only CE, perturb future/key/value tokens and reject shifted labels.

Tiny16:8 contexts,2 keys,4 values,32 tokens,1 query; two examples/context differ
only in final query key. Distinct values per context, each value appears4 times
overall. Same16 examples every optimizer step, AdamW lr.001,wd.01,clip1,
batch16; check every20, cap600 steps. First>=99% checkpoint; with16 labels this
requires16/16 and8/8 pairs. Failure blocks fresh/calibration phases. A predeclared
single-example diagnostic (<=300 steps, same LR) may isolate failed memorization
within the same90s cap; it does not rescue the16-example criterion.
After success record fixed-weight query/value-permutation/order/overwrite controls
and8 examples with the4 ordered value combinations excluded from tiny training.
Tiny memorization/control results are not fresh-data generalization evidence.

Fresh default: active4 keys/4 values,2 associations,32 tokens,2 query-key pairs,
unique values within context. All275 model logits still present. Sampling excludes
bindings (key_index mod4)==(value_index mod4), reserving them for final novel-binding
tests. This is a controlled restricted distribution, not all MQAR or EXP-001128/128.
Unseen-key/value-alphabet128 conditions are reported separately.

## Bounded exploratory calibration

Each starts from initialization42, batch16, same full-vocabulary CE/AdamW/clip,
no early stopping. Train pool1024, sampling with replacement using RNG314159;
validation128 separate examples (64 each A2/A4,T32). Fixed final-step checkpoint.
Validation every200 for monitoring, no adaptive changes. Select largest final
validation query accuracy, ties earliest listed ID. No final-test access.

| ID | Change from base |
|---|---|
| base | LR.001,1000 steps,1024 examples,2 supervised queries,A2,T32,K4,V4 |
| lr_low | LR.0003 |
| lr_high | LR.003 |
| steps | 2000 steps |
| pool | 128 examples, prefix of same pool |
| density | supervise1 of the same2 input queries, chosen by example index parity |
| curriculum | A2 first half, A4 second half; same1024 examples per bank |
| length | T64 |
| keys | active K128, V4 |
| values | active V128, K4 |

All other conditions fixed. Pool/alphabet/length variants necessarily alter
content; this is one-factor exploratory calibration, not matched-token performance
comparison. Curriculum/pool sizes/token and label counts explicitly logged.
Per-arm65s and total360s cap; retain incomplete/failed arms. Only complete arms
eligible; resource censoring is disclosed, never called a scientific loss.
Failure of every arm stops. Selection uses tuning validation, never sealed test.

## Fresh training and procedural seal

Seeds: tiny22001, calibration23001, fresh24001, final25001. Domain-separated
SHA-derived RNG streams by split/index. Train/validation/test exact content
hashes checked for overlap. Banks shared intentionally between calibration arms;
fresh banks/validation do not overlap tuning banks. No EXP-001 test access.

Before training a deterministic generator writes sealed_final.json and its SHA
commitment. This is a **procedural seal**, not cryptographic access control:
mechanical generation/oracle checks occur, contents are not inspected or scored.
Source/config and opaque data hashes are committed. Reviewer must not open that
blob before final weights are frozen. Selection then committed; train selected
setting from scratch42 on fresh24001 pool, same fixed number of steps.
Fresh validation only monitored; no further tuning/checkpoint selection.
Commit selected config, final checkpoint/hash and result before final evaluation;
code refuses access if these files are not committed byte-for-byte.

Final640 sequences,2 queries each: primary A2/A4 T32 (64 each), query counterfactual
(64), value permutation64, write-order reversal64, overwrite64, held-out bindings64,
length64 stress64, activeK128 stress64, activeV128 stress64. Controls derive from
primaryA2; they are correlated, not independent samples. Query changes only last
input key; pair score requires correct original and alternative different values.
Held-out bindings must include a queried forbidden pair. All task strata retained.

H2 uses primary256 queries and64 pairs; additionally require primary accuracy to
exceed train-most-frequent constant by>=.5 (absolute) for the qualification verdict.
All-strata robustness separately requires>=90% in every tag. No claim of general
recall if new bindings/overwrite/length/alphabet stress fail. Random baseline1/V
active; constant and per-key-majority estimated only from training, exact dictionary
parses input. Dictionary is an algorithmic oracle, no neural/new-method claim.

## Measurement, limits, stop

RTX4050 Laptop6GiB; existing Python3.12/PyTorch2.13+cu130, float32, deterministic,
TF32 off, CPU threads2. Synchronize CUDA; record wall/train time, tokens/queries,
loss/accuracy, gradient norm, peak allocated/reserved and environment/source hashes.
Training includes batch selection/verification,transfer,forward,backward,optimizer
and logging; exclude separately recorded validation. No throughput superiority.

Caps: tiny90s; calibration360s; final train120s; final eval60s; allocated2GiB.
Parent timeouts95/365/125/65s with5s kill grace. Expected5–10 GPU minutes based
on prior4.34s/100 Transformer steps, hard phase caps630s excluding small smoke.
Do not extend after outcomes. CPU audit can run separately<=180s. All failures,
partial steps, checkpoints and negative/OOD results retained. No new seeds,
hybrids, expensive/full training or push. Final report distinguishes bugs,
memorization, fresh in-domain generalization and stress failures.
