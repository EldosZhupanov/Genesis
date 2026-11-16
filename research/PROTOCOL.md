# GL0 — technical qualification, frozen before smoke access

This is an engineering test, not a confirmatory architecture comparison.
The selected immutable config is configs/smoke.json. Its source/config commit
must precede the run; results contain that commit and exact SHA256 hashes.

## Data and task

Single final query; four unique keys, values sampled independently with replacement
from32 classes. Each write has WRITE/key/value tokens. Disjoint distractor IDs
fill the middle; final QUERY/key has no target value. Keys and values are
categorical, not natural language or arithmetic. At32 tokens,14 are structural
and18 are distractors. Test lengths128,256,512,1024,2048 increase noise, NOT number
of facts. This is a weak single-query test, not Zoology MQAR or natural-language
memory. A deterministic dictionary solves it exactly without neural training:
the synthetic task alone cannot establish product value or general intelligence.

Seeds101,102,103 initialize models independently. Data seed44001 and stream names
train/smoke_eval are fixed, identical across all models.32 train steps,batch4,
length32,4096 training tokens/model. Eight evaluation examples at each length.
This size estimates no reliable population accuracy; chance is1/32=3.125%.
The same memory writes, queried key and target are held fixed across lengths;
only the intervening noise grows. Targets are never inputs to model.forward. No holdout for scientific claims is
consumed: all smoke examples are exposed development data afterward.

## Models and costs

Transformer(full causal attention), GRU, minimal SelectiveSSM, HGM(local causal
attention+GRU+learned feature gate).2layers,4heads,window32 where applicable.
Widths selected before labels/results by closest count to20,000 actual parameters,
within15%; counts/differences recorded. This tolerance is only for a tiny smoke.
Draft pilot targets1M with3% tolerance and10 seeds, but is NOT run now.
Same optimizer AdamW,lr0.001,weight_decay0.01,gradient clip1.0.
No tuning, early best-model selection, validation checkpoint selection, AMP or
model-specific learning rates in smoke. Different inductive biases may need
separate equal tuning budgets in later research.

Same steps and data DO NOT match FLOPs, energy or wall time. Log actual training
wall-time (includes sample generation/transfers/synchronization after setup),
forward-only evaluation diagnostic and CUDA allocated/reserved peak memory for
model+optimizer+all lengths. Peak is not per-length inference memory. Python SSM
scan and dense-mask window attention are reference implementations; timing cannot
rank best attainable architecture implementations or substantiate linear memory.

## Gates and budget

Pre-run: generator/oracle controls; causal prefix invariance for all four models;
state reset; local-window exclusion; finite nonzero memory/gate gradients; fit4
fixed examples as optimizer sanity; counts within tolerance. Independent reviewer
must inspect implementation. No claim of recall skill from overfitting.

Run: --device cuda, deterministic algorithms, seeded initializations, CPU2threads,
CUBLAS_WORKSPACE_CONFIG=:4096:8, no cudnn benchmark, global900s deadline. A native
operation is not preemptible by Python; wrap entire CLI with timeout1000. Failures
are records, not excluded. No overwrite; a failed technical run is retained if
implementation is corrected. Evaluation is fixed final weights, not best of runs.

Pass:12 COMPLETE records, finite loss/gradients, all five lengths evaluated,
paired train/eval hashes, all stored labels independently parsed by dictionary,
correct/total recomputed from predictions, files/hash verification. Success does
not require HGM to win or smoke models to exceed chance. Report all outcomes.
Inference-only ablation hooks exist but are OFF in smoke; changing a trained gate
at inference is not equivalent to separately training a fixed-gate control.

## Next research question — draft only

Before GL1: qualify that strong attention learns the data task; add overwrite,
interleaved writes and multiple queries (MQAR-style), and separately train
fixed-gate/no-attention/no-recurrence controls. Define parameter-matched and
compute-matched budgets separately. Candidate primary endpoint: long-context
accuracy gain of at least5 percentage points over strongest admitted baseline,
with paired seed uncertainty excluding zero, and an explicit resource constraint.
This endpoint is NOT frozen for a GL1 experiment and no such experiment is run.
Raw unsuccessful outcomes and unchanged GL0 protocol remain historical evidence.
