# EXP-001-MQAR-PILOT-001 — prospective technical pilot

Owner requested four trainable families, real MQAR and a bounded seed42 pilot.
This new instruction supersedes the earlier unrun single-query draft for this
pilot only. Do not edit earlier records. Freeze this protocol, configs,
models, generator, runner and analysis before observing pilot outcomes.

## Object and question

Four reference decoders: Transformer; DeltaNet; Gated DeltaNet; parallel local
attention + Gated DeltaNet with elementwise learned fusion. All use RMSNorm,
SwiGLU and a full-vocabulary output head. RoPE is used in attention. Delta
mixers use independently implemented short causal QKV convolution (kernel3),
normalized q/k, output normalization/gate and a sequential float32 state.
They are not faithful reproductions of all official GDN components or kernels.

Ungated update: S'=S+β(v−Sk)kᵀ. Gated update: D=αS;
S'=D+β(v−Dk)kᵀ. Sigmoid gates lie in [0,1] to floating-point precision;
alpha logit has fixed +4 initialization bias. No state/output clipping.
The full input's states are discarded between unrelated examples. Incremental
evaluation carries matrix, convolution history, KV and absolute position.

Width192, layers2, heads4 (head48), window32 for all families. Vocab275. Match
only active FFN width against target1,100,000, within5% (no padding weights):

| Family | FFN hidden | Parameters |
|---|---:|---:|
| Transformer | 608 | 1101888 |
| DeltaNet reference | 536 | 1097672 |
| Gated DeltaNet reference | 536 | 1099216 |
| Hybrid reference | 152 | 1099600 |

This is parameter-budget matching, not equal FLOPs/time or identical FFN
capacity. Both hybrid branches and observation statistics have real costs.
Training compute and end-to-end wall time are measured, not equated by name.

## Data and leakage contract

Procedural grammar: WRITE,key,value triples; noise tokens; four QUERY,key
pairs with distinct queried keys. No answer token is supplied after a query.
Supervision is only at the query-key position, predicting its value token ID.
128 keys,128 values,16 noise tokens; values sampled independently, collisions
allowed. Uniform value guessing has expected accuracy1/128, not 1/vocab275.
delay has no rewrite; overwrite rewrites one key to a different value and
always queries it once, plus three distinct other keys.

train data seed120001 with split train, index=step×batch+offset; fresh samples,
same examples/order for every model. T128, associations8/16; alternate delay
and overwrite, association count cycling deterministically. Validation split
has4 examples at T128/A8; never used for early stop, tuning or checkpoint choice.
SHA namespaces include length,association,task,split,index. Actual token-content
hashes must be duplicate-free within and across generated finite splits.

After ALL final checkpoints are saved/hashed, open pilot test at lengths
128/256/512/1024/2048, associations8/16/32/64, both tasks,2 examples per valid
cell. Minimum length is3×(A+rewrite)+2×queries. T128/A64 is infeasible for
both tasks: log2 INFEASIBLE cells, never silently reduce A. Thus38 valid
task cells,76 sequences,304 query answers per model. Test data are exposed
pilot data afterwards, never an untouched confirmatory holdout.

An independent parser reconstructs labels, last-write distance and overwrite
status using the serialized grammar. Compare every generated label to it.
First-write and most-recent-write-value rules and dictionary oracle are controls.
Report per-cell, per-distance, per-association, overwrite and overall counts.

## Execution and cost

First unit CPU/GPU smoke. Cost calibration: seed7, data seed120007,2 optimizer
steps per family, same dimensions; results are engineering timing, not a second
seed comparison. Additionally time one smoke evaluation at T128 and T2048 per
family; no pilot test data or quality metric is used by these cost probes.
Reset all models before pilot; no calibration weight transfer.

Pilot: one initialization seed42 per family,100 steps × batch4 × T128 =51200
presented tokens and1600 supervised queries per model. AdamW lr.001,
weight_decay.01, default betas(.9,.999)/eps1e-8, no schedule, gradient norm clip1.
float32, no autocast/TF32; deterministic algorithms, no cudnn benchmarking.
Validation every25 steps; final checkpoint only. Preserve all losses/failures.
No architecture/hyperparameter changes after seeing pilot quality.

Resource caps: calibration100s, pilot720s wall; parent timeout105/725s and kill
grace5s. Allocated CUDA cap5GiB checked during training. CPU/GPU smoke is small;
the entire bounded measurement campaign remains within15 GPU-minutes. Replay
may run on CPU. Timeouts/OOM/nonfinite values are retained as failures;
incomplete data budgets cannot be compared as complete runs. No retries to
rescue a failed pilot under the same ID. No multi-seed scaling in this cycle.

Training tokens/sec includes input tensors, transfer, backward, clipping,
optimizer and logging, excluding explicitly recorded validation phases.
Parent wall includes corpus construction, model setup, checkpoint saving,
validation/eval and timing repetitions. Keep both. Record peak allocated and
reserved memory with baseline and phase resets; do not call it total GPU power.

Prefill benchmark at T128/512/2048, batch1; one discarded warmup then3 repeats.
Each starts from fresh state; synchronize before/after GPU phases. Decode8
greedy output tokens incrementally using caches, synchronize phases; report
raw durations and rates separately. This measures decoder API processing,
not meaningful free-text generation quality. Model-only phase excludes initial
host input construction; parent/evaluation wall includes complete overheads.

Actual persistent cache storage counts KV, delta matrix and convolution history;
use storage sizes so a view retaining a large backing allocation is not hidden.
Local attention mask is dense; constant-size retained KV does not imply linear
training cost or constant peak VRAM. No optimized scan/sparse-kernel claim.

## Diagnostics, inference and stop

Hybrid logs mean recurrent gate, extreme-gate fractions, weighted output norms
and branch gradient norms. A gate value is not proof of causal usefulness.
On fixed final weights evaluate attention_only, memory_only, fixed_half and
no_delta_rule lesions on T128/512, A8. Both branches still execute: no compute
savings claim, no independently trained ablation claim.

Primary success is a valid, reproducible engineering pipeline and matched-data
measurements. Any accuracy comparison is exploratory single-seed. Record all
correct/total counts and sequence exact-match. Seed variance is NOT MEASURED;
do not manufacture it from multiple examples/repeated timings. Chance-level
learning means no architecture quality conclusion. A favorable hybrid outcome
requires fresh independent data, additional seeds and matched-cost evidence
before any superiority claim. A loss is preserved with the same rules.

Each result includes Git/source/config hashes, environment/driver/GPU/VRAM,
preflight evidence, raw data/predictions, checkpoint hashes, losses, wall/phase
times, memory, invalid cells, failures and constraints. Independent review before
run and after handoff; independent label audit and checkpoint replay afterwards.
Old GL0 and prior audit files remain unchanged. Stop after report and measured
resource estimate for a future series, which is NOT authorized automatically.
