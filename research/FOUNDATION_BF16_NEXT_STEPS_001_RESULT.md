# After BF16001 — separate next-stage proposal, 2026-11-26

**Primitive GO within the frozen configuration. Next decision: model GPU-gate
DESIGN ONLY. No model execution or further GPU budget is authorized.**
See FOUNDATION_BF16_001_RESULT.md; rawfreeze73c6402. One BF16run001 consumed.
Keep the previous preparation/next-steps record immutable; this is a new result record.

## What changed

Accepted FP32005 plus independently audited BF16001 demonstrate official generic
Triton GDN forward/state/backward on RTX4050SM89 for the checked small inputs.
They remove the previous missing-BF16 obstacle. They do not qualify full modelB,
prove B better thanA, or authorize pretraining. No first blocker in BF16001.

## Proposed CPU-only preparation of FOUNDATION MODEL GPU GATE004

1. Read the actual frozen modelA/B code/spec and identify all shapes/dtypes used by
   scaleS. Map differences from B1T64H2K32V32: model head sizes, zero/None h0,
   actual learned gate ranges, chunk boundaries, strides, padding/variable lengths,
   document resets, batch size and sequence lengths. Do not infer coverage from
   mere SM89/CUBIN compatibility or add mechanisms to architecture.
2. Design the exact official GDN adapter preserving mixed precision and key-by-value
   state. Establish CPU references and model-level full/chunk/token equivalence,
   save/restore state, causal correctness, padding/reset/position/rope semantics.
   Recurrent inference is no_grad; chunk supplies backward. Use proper GQA/KV caches
   and the existing3GDN:1globalattentionB layout; unchanged DenseGQA baselineA.
3. Compute fresh per-case memory budgets from actual parameter/state/cache/
   activations/backend workspace sizes and measured primitive costs.512MiB was
   an operator allowance, not an automatic full-model limit. BF16 whole campaign118.134s and
   compiler-call wall83.894s do not forecast other head shapes or full-model compilation. Model GPU-free
   availability must be measured in a future independently authorized intake.
4. Propose fair non-training prefill/decode and tiny gradient-correctness smoke
   matrix, matched batch/context/precision, independently bounded processes,
   warmup/repeats and explicit compilation split. Freeze tolerances, time/memory
   cap, owned cleanup and source-bound authorization before execution. No model
   quality claims or matched-compute claims from parameter matching alone.

CPU design should result in a reviewable manifest and separate request for one
new model-gate campaign; do not start Gate004 now. Language pretraining is a later
independent decision requiring data/tokenizer/license/heldout/provenance and a
training budget. No optimizer, extra seeds, cloud work, FP32 replay or push.

## Precision and engineering issues to carry forward

BF16 chunk FP32-state maxabs .00442282191 passed the predeclared state tolerance;
recurrent state maxabs2.8327e-7. Do not assume FP32-state dtype gives FP32 arithmetic
accuracy. Model-level tolerances need their own pre-GPU justification. Fixed-input
repeats are not stochastic model replications; two beta regimes do not cover all
learned representations or long-context behavior.

Finalallocated124928B was correctly retained in evidence. Frozen comment implying
all references already gone must not be retroactively edited; a future version
may clarify snapshot scope and explicitly test teardown separately. Keep sampled
nativefree distinct from continuous monitoring and reserved distinct from allocated.

Post-worker telemetry cannot certify GPU clocks during small timing measurements.
Future gate should define required timing metadata and variability criteria BEFORE
measurement, then preserve failures instead of tuning thresholds afterward.

Currentstatus: BF16PASS, primitiveGO (bounded scope), fullA/B/Gate004 NOT_TESTED.
