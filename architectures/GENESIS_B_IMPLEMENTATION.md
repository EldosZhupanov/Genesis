# GENESIS B-S implementation

Status: **REFERENCE_ONLY on CPU; ENGINEERING NO-GO at intake**, not optimized PASS.
Canonical [foundation.py](../src/genesis/foundation.py) and
[foundation_gdn.py](../src/genesis/foundation_gdn.py);
[gate report](../research/FOUNDATION_ENGINEERING_GATE_001.md).

`FoundationLM(FoundationConfig.scale_s('B'))`:d512,L12,h64,8 GDN heads;
layers0..11 repeat `[GDN,GDN,GDN,global GQA]` three times. Global GQA has8 query/
2 KV heads; dense SwiGLU width1152 in every block,V32768,untied head.
RMSNorm,attention RoPE and shared API match A. **68,693,584 parameters**,1.5070%
less than A; this controls approximate parameter budget, not compute or quality.
No MoE,TTT,KDA,Hyena,Titans,learned controller or external-memory additions.

## GDN specification

Five d-by-d projections q,k,v,output gate,output; two d-by-H gate projections;
depthwise causal q/k/v convolution width4 +SiLU; externally L2-normalized q/k;
FP32 decay/step parameters; head-shared RMSNorm then SiLU output gate.
Mixer count `5d²+2dH+2H+3dc+h`; block norms/FFN add `2d+3dm`.

With key-by-value matrix `M[B,H,K,V]`:

`D = alpha*M; M_new = D + beta*k*(v - k^T*D)^T; o=q^T*M_new`.

`log(alpha)=-exp(A_log)*softplus(a+dt_bias)` and `beta=2*sigmoid(b)`.
This is the declared negative-eigenvalue extension of the
[published gated delta recurrence](https://arxiv.org/abs/2412.06464v3), not a claim
of exact original-paper layer/checkpoint reproduction. In exact arithmetic with
normalized k,homogeneous write eigenvalues are alpha and alpha*(1-beta); bounded
homogeneous factors do not prove finite-precision long-context/model stability.
Initial A_log=ln(.1),dt_bias=-3. Their FP32 values and RoPE frequencies survive
bulk BF16 dtype conversion without prior rounding.

The official FLA0.6.0 adapter requests scale1,key-by-value state,precomputed beta,
no second sigmoid/key normalization. `allow_neg_eigval=False` refers to FLA's
internal sigmoid branch; precomputed beta is passed through and can exceed1.
This API interpretation is statically reviewed; **GPU equivalence is untested**.

| Backend | Purpose | Qualification |
|---|---|---|
| `reference` | independent direct PyTorch recurrence | small CPU model/gradients PASS |
| `oracle_chunk` | independent triangular residual solve | CPU recurrence/gradient oracle PASS |
| `fla_chunk` | official Triton prefill/backward | vetted source; SM89 execution NOT TESTED |
| `fla_recurrent` | official fused inference decode | no-grad only; execution NOT TESTED |

No silent backend substitution exists. FLA kernels use an isolated vetted wheel;
the venv was not modified. See pinned [dependency intake](../experiments/FOUNDATION-ENGINEERING-001/DEPENDENCIES_INTAKE.json)
and [review](../experiments/FOUNDATION-ENGINEERING-001/DEPENDENCY_REVIEW.json).
Failure occurred before FLA import; there is no measured kernel incompatibility
and no GPU scan performance result.

## State and limits

Nine FP32 matrices + convolution histories accompany the three global KV caches.
At B1,h64,H8,matrix payload is1.125MiB; BF16 conv history0.0791MiB; global BF16
KV6MiB at T4096. All double at B2. These are tensor-payload estimates, not measured
GPU peak memory. Global attention keeps total cache O(T).

Right padding masks write/decay and preserves last valid convolution history;
row reset clears matrix/history and invalidates attention history. State is
explicit,functional and serializable. Conv history is cloned to avoid retaining
the entire prompt's storage. KV concatenation and mask/reset storage limits are
the same serving limitations documented for A.

CPU tests include rectangular/nonzero state,chunk/scan identities,all six primitive
gradient paths,orthogonal overwrite,complete small-model streaming,causality,
padding/resume,reset,persistence and finite gradients. Full-scale S forward,
official chunk/recurrent equivalence,BF16 accuracy,long-context stability and all
performance measurements were not reached. B cannot receive ENGINEERING GO until
those gates pass in a new prospective bounded run after intake diagnosis.
