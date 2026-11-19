# FOUNDATION KERNEL GATE003 — blocked before GPU

2026-11-19. **NO-GO for the proposed256MiB additional allocated-memory
contract. Optimized GDN/SM89 compatibility remains NOT_TESTED.**

Static preflight found that the installed Triton3.7.1 standard NVIDIA autotuner
allocates a256MiB L2-flush buffer while live operator inputs/workspaces coexist.
Thus even the smallest requested operator cannot meet a256MiB *total additional
PyTorch allocated* cap on this default cold-autotuning path. No GPU campaign was
started; the300s GPU allowance was not consumed. No runtime OOM was observed.
This is a contract/design result, not a failure of CUDA or GDN mathematics.

## Preserved state and provenance

Branch research/foundation-kernel-gate-003 from clean134e74e. Read all seven
requested project documents; Gate001/Diagnostic002 and architecture specification
remain unchanged. PRESERVED_FILES.json protects471 pre-existing tracked files;
only NOW.md,GENESIS_STATUS.md,research/research_log.md may receive live updates.
No model implementation, historical protocol/checkpoint/data/result changed.
No push, install, driver update, FLA import or GPU kernel work. One unintentional
legacy CPU optimizer unit test ran; see the incident below. No requested model
training/optimizer experiment was launched.

Prospective source/config/CPU-fixture freeze765b8e7; evidence/incident record
a88ab17. Final independent review: PASS for static-stop handoff, explicitly
not runtime harness certification or permission to execute. It verified43 frozen
source hashes against both current bytes and765b8e7.

Artifacts: [prospective blocked protocol](../experiments/FOUNDATION-KERNEL-003/PROTOCOL.md),
[config](../experiments/FOUNDATION-KERNEL-003/CONFIG.json),
[dependency check](../experiments/FOUNDATION-KERNEL-003/DEPENDENCY_CHECK.json),
[static evidence and metadata](../results/foundation_kernel_003/design001/),
[CPU audit](../tools/audit_foundation_kernel003.py).
The GPU implementation plan/tool is unexecuted and guarded; it is not certified
as a complete working GPU harness. A future record must review it before launch.

## Source qualification

[Paper2412.06464v3](https://arxiv.org/abs/2412.06464v3), Yang/Kautz/Hatamizadeh,
ICLR2025. The official MIT [FLA implementation](https://github.com/fla-org/flash-linear-attention/tree/413ad2c655ece57b94bc9ddc51fdbd43cf09d984)
is fixed to v0.6.0 /413ad2c655ece57b94bc9ddc51fdbd43cf09d984.
Restored the same audited fla-core0.6.0/einops0.8.2 wheels, no pip installation.
Wheel SHA256 matches the prior dependency intake; all extracted bytes match wheel
contents and all RECORD hashes/sizes verify. Counts405/31 include the unhashed
RECORD entries themselves; old review404/30 counted hash-bearing entries.
Five focused FLA source files match the immutable official Git revision bytewise.
Installed metadata: torch2.13.0,Triton3.7.1,numpy2.5.4. PyTorch runtime version
read by CPU preflight:2.13.0+cu130. No dedicated GPU/native-version/memory
qualification probe or GPU campaign was performed; legacy collection availability
queries are recorded in the incident below.
Historical RTX4050 SM89/UUID/driver/API observations belong to Diagnostic002 and
are not silently presented as freshly measured hardware data here.

API inspection: q/k[B,T,H,K],v[B,T,HV,V],h0/final[B,HV,K,V] with
state_v_first=False; scale1; log(alpha) gates. chunk_size16/32/64 supported;
choose64. Recurrent kernel inference only; chunk autograd exposes all6 requested
input gradients including h0. Precomputed beta in(0,2) can be supplied without
internal sigmoid; allow_neg_eigval controls internal2*sigmoid only. Some chunk
triangular products explicitly use TF32; Torch's TF32 flag does not override them.
These are source facts, not runtime compatibility certification.

## Decisive memory evidence

Independently verified call chain in the exact installed/reviewed sources:

1. FLA wy_fast.py multi-config fla_cache_autotune; FLA_CACHE_MODE=disabled
   bypasses cached choices, then invokes Triton Autotuner.run.
2. runtime/autotuner.py invokes its benchmarker for a cold configuration.
3. NVIDIA driver.get_benchmarker returns triton.testing.do_bench.
4. testing.do_bench invokes get_empty_cache_for_benchmark.
5. backends/nvidia/driver.py:376–377 sets cache_size=256*1024*1024 and returns
   torch.empty(cache_size//4,dtype=torch.int,device='cuda').

The actual input tensors must remain alive during that benchmark. Therefore
additional allocated bytes >268435456, independently of timing and of the old
CUDA/NVIDIA free-memory discrepancy. The current per-process cap would prevent
that allocation; intentionally running into it would not test GDN/SM89 validity.
The source hashes/excerpts are retained in static_memory_evidence.json.

| T | FP32 payload bytes | Modelled workspace/adjoints bytes | Mandatory autotune bytes | Planning estimate incl128MiB reserve |
|---:|---:|---:|---:|---:|
|16|33024|327680|268435456|403013888|
|64|82944|1114112|268435456|403850240|
|128|149504|2228224|268435456|405030912|
|256|282624|4456448|268435456|407392256|

Both dtypes are recorded in MEMORY_ESTIMATE.csv. Maximum estimate388.51953125MiB;
this includes a declared128MiB allowance, not measured overhead. The initial
132.51953125MiB estimate omitted the L2-flush buffer; that insufficient calculation
is retained in preflight/INDEX.json. Caught before freeze/execution; no after-result
budget change. Proposed512MiB is not a proven peak or an active replacement cap.

## What actually passed

32 deterministic CPU fixtures: all requested T, two beta regimes, zero/nonzero
state, FP32/BF16 qkv (g,beta,h0 FP32). Existing immutable sequential and independent
triangular CPU oracles agree in FP64 on the same quantized inputs. Four gradient
cases check q,k,v,g,beta,h0 against both formulations,24 gradient tensors total.
Inputs/references and hashes are retained; these are not trained checkpoints.

Independent read-only agent confirmed the decisive autotuner call path and the
contract contradiction, recomputed oracle/objective checks and rejected zero
gradients. It identified prospective harness defects in token-state checking and
final-status reconciliation; hardened before freeze. Separate CPU auditor
recomputes all32 cases/24 gradients, rejects zero-gradient counterexamples and
checks471 protected hashes. This remains an agent review, not external peer review.

CPU test results, source commit/hashes and exact commands are in design001 metadata
and verification.json. GPU timings, compilation time, actual peaks, free bytes,
GPU gradients and GPU witnesses do not exist for this stage. Do not substitute
CPU correctness or historic Diagnostic002 bytes for any of them.

## Test-selection incident (retained, not a qualification result)

First regression filter excluded CUDA and small_batch_can_be_fitted but omitted
the legacy test_train_save_predict_micro_contract. It ran two CPU AdamW steps on
one synthetic example (1,101,888parameter historical Transformer,64tokens,
2supervised queries). Retained original unit-test result: training0.086454876s,
whole job0.142310526s. This **violated the no-optimizer-loop instruction**; it was
not a requested experiment and contributes no GDN evidence. Its new checkpoint
was created only in pytest's temporary directory; historical checkpoints unchanged.
First suite interrupted:105passed/19deselected/61.26s,exit2. Then corrected filter:
130passed/10deselected/64.19s,exit0. All ten new gate tests passed in that run.
Legacy pytest collection evaluates CUDA availability decorators, even when CUDA
tests are deselected; those queries are not GPU kernel execution or a timed gate
campaign. No optimized kernels, SDPA smoke, model GPU allocation or JIT ran.
Incident/result/checkpoint hash preserved in design001; do not claim literal zero
optimizer execution for the entire task.

## Required statuses

| Field | Qualification status | Actual observation |
|---|---|---|
|CUDA_EXECUTION|FAIL to qualify|NOT_TESTED; static preflight blocked, no CUDA malfunction observed|
|FLA_IMPORT|NOT_TESTED|No import|
|RECURRENT_KERNEL|NOT_TESTED|No GPU call|
|CHUNK_KERNEL|NOT_TESTED|No GPU call|
|GRADIENTS|NOT_TESTED|CPU oracle gradients only|
|BF16|NOT_TESTED|CPU fixture generation only|
|MEMORY_BUDGET|FAIL|Static incompatibility of default cold autotune with256MiB cap|
|OVERALL_KERNEL_GATE|NO-GO|CONSTRAINT_BLOCKED; GPU hardware compatibility unknown|

CUDA_EXECUTION uses the requested PASS/FAIL qualification enum; the separate
observation NOT_TESTED prevents interpreting it as a runtime CUDA failure.
No optimized PASS, no architecture speed/quality claim, no Gate004 execution.

## GPT-6 handoff

Gate003 stopped statically, as instructed when the proposed memory contract is
incompatible.256MiB standard Triton autotune L2-flush buffer plus live payload
exceeds256MiB cap. Proposed revised512MiB cap, retain1GiB free headroom/300s.
32 CPU cases/24 gradient tensors/471 protected hashes auditable; GPU campaign
not launched (campaign wall0s; legacy collection availability queries excepted).
Next: explicitly freeze an accepted prospective memory amendment and obtain
independent pre-run review, then one bounded generic-FLA campaign. Do not rerun
Gate001, train, switch architecture or declare optimized GDN qualified yet.
