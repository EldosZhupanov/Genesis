# FOUNDATION ENGINEERING GATE001 — result

Date: 2026-11-18. **ENGINEERING NO-GO: CUDA intake memory gate failed.**
CPU reference qualification passed. Optimized GPU compatibility, streaming and
performance remain **NOT TESTED**. This does not reject the hybrid mathematics or
establish that either scale-S model cannot fit. No model training was performed.

## Evaluated object and freezes

Branch `research/foundation-engineering-gate-001`, clean base `6b41653`.
Original model/protocol/analysis freeze `511d570`; first launcher-failure evidence
`d12af8d`. Prospective parser-only repair and downward budget amendment `f93b7ce`;
run002 raw evidence and deterministic analysis `f648e6e`.

The [protocol](../experiments/FOUNDATION-ENGINEERING-001/PROTOCOL.md),
[configuration](../experiments/FOUNDATION-ENGINEERING-001/CONFIG.json),
[amendment](../experiments/FOUNDATION-ENGINEERING-001/AMENDMENT_001_PRECUDA_LAUNCH.md)
and [independent pre-run review](../experiments/FOUNDATION-ENGINEERING-001/AMENDMENT_001_REVIEW.json)
are retained. No old protocol, checkpoint or raw result was edited. All386
protected historical tracked files match their pre-task SHA256 values.

| Candidate | Specification | Parameters | Status |
|---|---|---:|---|
| A-S | 12 global GQA layers, d512,8 query/2 KV heads,h64,FFN1536,V32768 | 69,744,640 | CPU reference passed; GPU not qualified |
| B-S | 9 GDN +3 global GQA layers, repeated GDN/GDN/GDN/GQA,FFN1152 | 68,693,584 | CPU reference passed; optimized backend untested |

Exact counts match both the previous analytical calculator and instantiated torch
meta shapes. B has1.5070% fewer parameters; parameter matching is not compute
matching. Both use RMSNorm, RoPE at attention layers, dense SwiGLU, untied output
head and the same engineering byte codec. This is a proposed integration of known
components, not a checkpoint reproduction or an architectural novelty claim.

## Hardware and software evidence

[Post-run host observation](../results/foundation_engineering_001/analysis001/HOST_OBSERVATION.json)
and raw telemetry record RTX4050 Laptop,SM89,6141MiB,driver591.62; Python3.12.13,
torch build2.13.0+cu130/CUDA13.0 and installed Triton3.7.1. The PyTorch distribution
metadata version is2.13.0; its build suffix is recorded separately. WSL exposes
about8.73GiB RAM; `/proc/meminfo` is retained. `nvcc` is absent from PATH.

CUDA availability and its free-memory query succeeded in run002. The runtime API
version, actual dtype support and SDPA kernels were not reached: they must not be
inferred from the installed build or SM number. No model GPU tensor, gradient,
optimizer, FLA import or JIT operation was reached.

Vetted dependencies were downloaded/extracted to `/tmp/genesis_gate_deps`, with no
venv installation. [Intake](../experiments/FOUNDATION-ENGINEERING-001/DEPENDENCIES_INTAKE.json)
pins official PyPI wheels and SHA256: `fla-core0.6.0` (MIT,1,085,221bytes) and
`einops0.8.2` (MIT,65,638bytes). Wheel RECORDs, focused upstream source and import
closure were independently reviewed; see [dependency review](../experiments/FOUNDATION-ENGINEERING-001/DEPENDENCY_REVIEW.json).
This is a bounded code review, not a security proof. Neither isolated package was
imported by the failed campaign. Existing torch is used, not upgraded.

### Optimized backend selection

The candidate is official FLA0.6.0 generic Triton
`chunk_gated_delta_rule` for prefill/backward and
`fused_recurrent_gated_delta_rule` for no-grad decoding. Its CUDA extra requires
torch>=2.7 and Triton>=3.3; installed versions satisfy those lower bounds. This
does not certify this version combination or SM89 execution. Optional TileLang,
Gluon,TMA and alternative fast dispatch are disabled prospectively. **No optimized
GDN kernel has been empirically qualified here on SM89.**

There is no observed kernel incompatibility to diagnose or replace: intake stopped
before the kernel import. The local independent scan and triangular solve remain
CPU correctness oracles; they are not a supported fast GPU fallback. No Python
scan versus fused-SDPA speed comparison was made. A would explicitly select native
SDPA Flash for unmasked BF16/FP16 and Math for masked/FP32 correctness paths; actual
GPU backend tests did not execute.

Primary references: [GDN paper v3](https://arxiv.org/abs/2412.06464v3),
[authors' repository](https://github.com/NVlabs/GatedDeltaNet),
[FLA0.6.0 source](https://github.com/fla-org/flash-linear-attention/tree/v0.6.0),
[pinned chunk operator](https://github.com/fla-org/flash-linear-attention/blob/v0.6.0/fla/ops/gated_delta_rule/chunk.py),
[pinned recurrent operator](https://github.com/fla-org/flash-linear-attention/blob/v0.6.0/fla/ops/gated_delta_rule/fused_recurrent.py).
Package-source checks were static; upstream benchmark claims are not local results.

## Mathematical and state contract

Canonical state is key-by-value `M[B,H,K,V]`FP32. With normalized keys:

`D_t = alpha_t M_(t-1)`

`M_t = D_t + beta_t k_t (v_t - k_t^T D_t)^T`, `o_t = q_t^T M_t`.

Transposing this state gives the published value-by-key gated delta recurrence.
The implemented variant uses `log(alpha)=-exp(A_log)*softplus(a+dt_bias)` and
`beta=2*sigmoid(b)` (nominally0<beta<2). Thus it permits negative eigenvalues of
the homogeneous write operator; it must not be described as the original
beta<1-only configuration. FLA receives precomputed beta, normalized keys,
`scale=1`, `state_v_first=False`, with no duplicate normalization or sigmoid.
Its `allow_neg_eigval=False` flag is left false because that flag controls the
*internal* sigmoid transform; it does not clamp precomputed beta. Static source
checks confirm this argument path; GPU equivalence is still untested.

The second independent CPU oracle solves the triangular system of write residuals
within each chunk, rather than copying the sequential loop. It covers rectangular
state, nonzero nonsymmetric initialization and beta approaching2. CPU tests use
float64 for recurrence/gradient checks and FP32 for complete small models.

| Check actually run | Scope and result |
|---|---|
| Direct scan vs triangular solve, outputs/final state | chunk sizes1/3/7; atol1e-9,rtol1e-7; PASS |
| Finite-difference gradcheck + independent gradients | q,k,v,log-alpha,beta,initial state; PASS |
| Selective overwrite, orthogonal association preservation | explicit exact-key case; PASS |
| Full/token/chunk, causal future perturbation | small complete A/B,atol1e-5,rtol1e-4; PASS |
| Right padding, zero-length rows and continuation | small A/B; PASS |
| Per-row resets and synchronous packed-document boundaries | small A/B; PASS |
| Serialized inference-state continuation | exact restoration,config mismatch rejection; PASS |
| Every parameter receives finite gradients | small A/B; PASS |
| One selected output-head parameter finite difference | eps1e-3,abs1e-5+rel1e-2; PASS; not a whole-network Jacobian |
| FP32 decay/rotary values retained on BF16 conversion | dtype conversion only; PASS |
| S parameter counts | meta shapes vs independent formula; PASS; no S forward |

Before repaired-source freeze, CPU regression: **110passed,10deselected,30.36s**,
`CUDA_VISIBLE_DEVICES=''`. Five historical optimizer-training tests and five
historical CUDA tests were excluded deliberately. The CPU checks are meaningful
but do not validate GPU BF16 errors, optimized chunk/recurrent equivalence,
long-context numerical stability or scale-S GPU state handling. Numerical GPU
tolerances were frozen before any attempt and were not relaxed.

## Actual execution and failure evidence

| Run | Evaluated source | Parent wall | Result |
|---|---|---:|---|
| run001 | 511d570 |0.268944490s| Python IndentationError before any worker import; INCOMPLETE |
| run002 | f93b7ce |6.506816427s| CUDA free-memory intake gate failed; worker4.793295020s; FAILED |

Combined observed parent wall **6.775760917s**. No watchdog SIGTERM/SIGKILL, OOM,
kernel failure or numerical discrepancy occurred. The599s repaired cap plus
run001 observed elapsed is599.268944490s<600s; the unused allowance is not permission
for another attempt under this frozen stop rule.

Run001 exposed an accidentally indented module-level assignment added after an
earlier compile check. CPU tests did not parse the entrypoint and independent
review missed it. Raw failure is retained; a prospective amendment repaired the
parser only, added four AST/CLI-help regression cases, and reduced the budget.

Run002 raised `Less than5120MiB freeVRAM at intake` after
`torch.cuda.mem_get_info()` and before the4608MiB allocator cap or FLA import.
The raw label `REFERENCE_ONLY` is a generic pre-backend failure label, **not** proof
that a reference GPU execution ran or that FLA lacks support.

**Observability limitation:** the worker raised before saving the exact CUDA free
and total byte counts. Initial parent `nvidia-smi` reported5920MiB free; a later
read-only query also reported5920MiB and no listed compute process. These are
different observations at different times through different APIs. They cannot
recover the missing intake count or prove which allocation caused the discrepancy.
CUDA/driver initialization overhead is a plausible explanation, not an established
root cause. No process was killed or environment changed to rescue the test.

## Performance and memory result

**0/20 timing cells,0 GPU numerical comparisons,0 optimizer steps.** Prefill,
decode,tokens/sec,peak allocated/reserved,forward/backward and optimizer latency
are **N/A: not executed**. There are no model speed or energy measurements.
Telemetry is not an energy integration. The analysis `audit=PASS` means the retained
negative record is internally consistent; it is not a correctness/performance PASS.

[Static estimates](../results/foundation_engineering_001/analysis001/STATIC_ESTIMATES.json)
are explicitly analytical. At batch1,T4096,BF16 KV payload is A24MiB vs B6MiB;
B additionally needs1.125MiB FP32 recurrent state and0.0791MiB convolution history.
At batch2 these double. Full-vocabulary BF16 logits alone are256/512MiB. These
exclude driver,allocator,activations,scratch and transient old/new KV coexistence.
Global attention remains O(T) cache; B is not a constant-memory model overall.

## Decision and next action

- CPU_IMPLEMENTATION: **PASS within tested small-shape scope**.
- GPU_INTAKE: **FAILED** under the frozen5120MiB free-memory requirement.
- B_ENGINEERING: **NO-GO / optimized compatibility unresolved**.
- A_GPU_BASELINE: **NOT QUALIFIED by this gate**, remains a full alternative.
- PERFORMANCE_COMPARISON / LANGUAGE_QUALITY: **NOT MEASURED**.

Next is a separately authorized, tiny **CUDA memory-observability diagnostic**,
not model training or automatic repeat of this campaign. It should persist byte
counts before any assertion and separate CUDA initialization,allocator and library
loading. Only after explaining that result should a new prospective kernel gate be
considered; do not quietly lower this gate's threshold. See
[FOUNDATION_NEXT_STEPS](FOUNDATION_NEXT_STEPS.md) and the
[reproduction package](../results/foundation_engineering_001/README.md).

## GPT-6 handoff

A/B canonical source implemented; counts69,744,640/68,693,584,CPU110PASS/10excluded.
No training or checkpoint edits. Repaired freezef93b7ce,rawf648e6e; run002 failed
at CUDA freeVRAM<5120MiB before FLA/model execution. Actual combined parent6.775761s;
all planned GPU timings missing. Do not infer incompatibility, fit failure, B speed
or quality advantage. Diagnose the missing exact CUDA byte-count observation in a
new bounded protocol before further GPU qualification. C-MoE remains deferred.
