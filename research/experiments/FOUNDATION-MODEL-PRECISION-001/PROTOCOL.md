# Precision/upstream001 — prospective CPU-only diagnostic protocol

Date2026-11-26. Prior Gate004 blocked design remains byte-identical, no GPU launch.
Use experimental-methodology/reproducibility discipline; this is deterministic
arithmetic diagnosis, not a stochastic model-quality comparison. One original
initialization40004, no optimizer or changed weights; ten-seed inference is not
applicable to this controlled numerical test.

H1: full/token FP32 differences originate in finite-precision operations with
shape-dependent reductions and amplification, rather than state/mask/position
semantics. Falsify by controlled identical-input core/state inconsistency or
persistent semantic discrepancy under FP64 arithmetic. Do not infer cause merely
from final maxabs. Preserve old atol2e-5/rtol2e-4 and all36violations.

H2: explicit precision islands can lower model arithmetic error using exactly
the same quantized weight values. Falsify if no fixed candidate improves score,
fails isolated confirmation or introduces unsupported kernel/state/dtype semantics.
P0..P7/P8 semantics/rule/fixtures/targets and CPU budgets are CONFIG.json.
Exploratory score is max(logit relativeL2/.05, maxselected gradient relativeL2/.15,
absoluteCEdeviation/.02). These are research targets retained from model draft
plus a fixed CE guard, NOT execution tolerances or fitted GPU PASS criteria.

P8: at most two disjoint improving island sets, chosen deterministically before
one combined run. No arbitrary combinations or subsequent search. Select lowest
score (ID tie-break) and lock its record before loading confirmation17/33 fixtures.
Always retain failures; if candidate misses targets, confirmation is diagnostic
and cannot upgrade readiness. No new seed; same frozen value hashes each variant.

Record operand/output/gradient dtype, maxabs/RMS/relativeL2, reference norm,
numerator norm, CE deviation, gradient cosine/norm/normalized elementwise error,
per-layer drift and exact value/dtype hashes. Interpret qk_core as FP32 retained
normalization AND core dtype, not normalization alone. Do not cast a previously
rounded BF16 result and call it FP32 projection. New casts promote existing exact
quantized values, never regenerate FP32 master weights for an ablation.

FP32 per-operation tracing uses old model and new adapter separately, then
instrumented equivalent path, same inputs/weights. Trace embeddings/residual,
qkv projections, conv windows/history,SiLU,qknorm,a/b,gates,core updates/readout,
outputnorm/gate,GQA,FFN,logits. Local same-input replay separates incoming drift
from operation/reduction shape. FP64 controls describe all exceptions explicitly.

Own-reference mixed-precision baseline is identical quantized weights promoted
FP32, explicit double attention accumulation and triangular GDN. True-double
control promotes fixed original coefficients and uses double gate/core arithmetic;
original float32-derived RoPE frequencies are fixed coefficients, not re-estimated.
Neither CPU path is GPU kernel evidence. Gradient-storage rounding is reported
separately as cast(reference gradient to actual storage dtype) error; residual
is algebraic, not a unique causal attribution.

Upstream risks tracked source/reachability/CPU-reproduction/GPU-status separately.
Strong/weak/zero/random decay and multi-chunk/gate-grad tests use independent CPU
oracles; upstream numerical claims remain author/reporter claims. No -inf reset:
reject nonfinite gate/state before operator and retain boundary-reset contract.

CPU workers run fresh with CUDA_VISIBLE_DEVICES empty, two Torch threads,
max120s/cell, bounded own-process cleanup. Exploratory cap1200s, confirmation300s,
diagnostic300s. No official FLA/model code imports, Triton JIT or GPU/API probes.
No model tensors simultaneously live across workers. Save first traceback/error
without retry under same run ID. Tests/development failures get new record IDs.

Before diagnostic run: source/config/fixture freeze and independent source-bound
CPU pre-run review. Historical code/results/cache untouched. After run: independent
review of weight identity, error ledgers, selection/confirmation, upstream scope,
resource/JIT caveats. GPU readiness cannot be PASS without a separate executable
GPU runtime/actual-entrypoint CPU integration and owner authorization.

Ledger labels: first nonzero means maxabs>0; first significant means maxabs>1e-6
or relativeL2>1e-6, a localization marker rather than an acceptance threshold.
Local same-input GEMM/GEMV/explicit-sum and conv-window/FP64 replay controls are
fixed before tracing. Quantization diagnostics compare promoted quantized weights
with original FP32 weights separately from actual-BF16 versus quantized-reference.
