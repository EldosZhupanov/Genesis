# GENESIS A-S implementation

Status: CPU reference qualified; **GPU engineering NOT QUALIFIED** by gate001.
Canonical code: [foundation.py](../src/genesis/foundation.py),
[tests](../tests/test_foundation_engineering.py),
[gate report](../research/FOUNDATION_ENGINEERING_GATE_001.md).

`FoundationLM(FoundationConfig.scale_s('A'))`:12 pre-norm decoder blocks,d512,
8 query heads,2 KV heads,head64,dense SwiGLU width1536,V32768. RMSNorm epsilon1e-6,
q/k head RMSNorm,RoPE theta10000,no dropout,bias-free projections,untied vocabulary
head. Exact **69,744,640 learned parameters**, checked by meta shapes and independent
formula. Random initialization only; no language-model checkpoint was trained.

For Hkv=2,h64, attention mixer count is
`2d²+2d*Hkv*h+2h`; each block adds `3d*m+2d` for FFN and residual norms. Common
embedding/head/final norm count is `2Vd+d`. Counts include q/k norm weights.

Forward interface is `model(ids,state=None,lengths=None,reset=None,
backend='reference',last_only=False) -> (logits,FoundationState)`.
The backend selector controls GDN only and is ignored by A. CUDA unmasked BF16/FP16
attention explicitly selects native PyTorch SDPA Flash; masked/FP32 paths select
Math. No GPU support assertion is made until that selected kernel actually runs.

State stores rotated K,unrotated V,validity metadata and per-row next positions.
Cached multi-token calls use an offset causal mask; single-token all-valid decode
attends to the complete prefix. Right-padded inputs and row resets are supported
at call boundaries. `document_forward` splits at shared batch boundaries. It does
not implement arbitrary asynchronous internal document packing. Restoration uses
a config hash and CPU tensor payload, with explicit device transfer.

The KV cache uses functional `torch.cat`, not a preallocated serving cache.
Resets mask old positions rather than reclaiming capacity; padding slots also
occupy storage. This is a correctness prototype, not production serving. BF16 KV
payload is `2*L*B*T*Hkv*h*2` bytes (24MiB at B1,T4096), plus metadata and transient
copies. Full-vocabulary logits are included in planned prefill timing.

The shared `ByteTokenizer` is a reversible UTF8 engineering codec with32768-ID
interface; it is not a learned32k tokenizer. Synthetic full-vocabulary IDs are
load-test inputs, not meaningful text tokens. No pretrained weights or data are
downloaded. Existing EXP models/callers are unchanged.

CPU small-model tests cover full/token/chunk equivalence,causality,padding/resume,
row/document reset,state persistence,finite parameter gradients and one head-weight
finite difference. Scale S has count verification only. Gate001 stopped before
all GPU model execution, so latency,throughput,peak VRAM,SDPA dtype behavior and
GPU BF16 versus FP32 agreement remain unmeasured. A remains the required baseline
and fallback candidate; no quality advantage of B has been established.
