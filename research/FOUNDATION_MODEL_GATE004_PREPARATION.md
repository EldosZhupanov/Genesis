# FOUNDATION MODEL GATE004 — CPU preparation and stop decision, 2026-11-26

**GO_DESIGN_ONLY. NO-GO_PRE_RUN. No GPU campaign was run or authorized.**
Both exact architectures, CPU integration, controlled fixtures, cache seed and
prospective matrix are prepared. Full-scale B fails the initial FP32 streaming
criterion; its CPU BF16 rounding also exceeds draft model error targets. These
findings plus unbounded unvisited JIT costs prevent an execution-ready manifest.
No thresholds were widened and no CPU result is an optimized GPU PASS.

Accepted FP32-BACKWARD005 and BF16001 remain primitive GO within original shapes.
The new findings do not revoke those results, establish FLA/SM89 incompatibility,
reject B's architecture or measure language quality. A remains the full baseline.

## Provenance and preservation

New branch `research/foundation-model-gate004-preparation`, clean base8bc3367.
Source/design/evidence freeze **c1937285a75376dab4ee8af8a3b3d920d7aa3f3e**.
[Source map](../experiments/FOUNDATION-MODEL-GATE004/SOURCE_SHA256.json):359hashes,
SHA482f9683d31892df65ba503ef138999db5ebde1c9e13656729d4d661103472c2.
CPU evidence map93files; original343source/1552history/97CPUevidence/39BF16raw,
36FP32raw and596original FP32cache/595BF16seed hashes verified. All pre-task
tracked files/checkpoints additionally captured in HISTORICAL_SHA256.json.
Ancestry e7ec2af/be76c58/afdbb7e/73c6402/8bc3367 checked; consumed old claims
preserved. No new model GPU claim, external approval or run001 exists.

Static wheel/RECORD verification: FLA0.6.0 SHA b0708b70e0b119cd58a0a5146ea56cb175cef6ed969d8ac60267e3e077ce3ebd,
einops0.8.2 SHA54058201ac7087911181bfec4af6091bb59380360f069276601256a76af08193;
405/31RECORD entries match. Installed metadata torch2.13.0,triton3.7.1,numpy2.5.4;
historical Torch build2.13.0+cu130. No updates/installations. GPU device/interface/
availability/free-memory not re-probed: CUDA-first real intake is a future task.

## Actual A/B configuration and integration status

| Attribute | A | B |
|---|---:|---:|
| Actual parameters |69,744,640|68,693,584|
| d_model / layers |512 /12|512 /12|
| GQA / GDN layers |12 /0|3 /9|
| Query/KV heads |8 /2|8 /2|
| GDN heads; K,V |n/a|8;64,64|
| Dense SwiGLU width |1536|1152|
| Vocabulary |32768|32768|
| Actual mixed-weight bytes |139,489,280|137,387,456|

Untied embedding/head, no projection biases, RMSNorm eps1e-6, q/k head RMSNorm,
RoPE theta10000 and FP32 per-position angles at global attention. B pattern
GDN/GDN/GDN/globalGQA repeated3. Conv4 depthwise q/k/v+SiLU, q/k L2 eps1e-6,
output gate+shared head norm64. Same parameters/formulas, no MoE/new controllers.
Canonical historical files are untouched. New subclass integration preserves
original initialized weights/RNG order and uses an injected official-call contract.

Model weights/activations BF16 except144 A_log/dt_bias scalars FP32 in B (576B).
a/b linear projections execute in BF16, then gate nonlinearities FP32. StateFP32
does not imply FP32 arithmetic. TF32 off is proposed for GPU. Actual CPU dtype/
stride ledger includes every parameter/buffer, SDPA inputs, operator boundaries
and unique state storages: [MODEL_LAYOUTS_002](../results/foundation_model_gate004/preparation/MODEL_LAYOUTS_002.json).

Observed B1T9H8K64 qkv strides before adapter `(9,1,576,9)`; after contiguous
`(4608,512,64,1)`. Gates `(72,8,1)` FP32. A/B logits `(294912,32768,1)` BF16.
General contiguous `[B,T,H,K]` strides `(THK,HK,K,1)`; state `[B,H,K,V]`.
Future GPU runtime must record actual values again, not assume CPU observations
prove GPU layouts. Adapter supplies scale1/chunk64/key-by-value/no duplicate
normalization or sigmoid; recurrent no-grad, chunk backward. No Python scan is
presented as optimized GPU performance.

## Primitive-to-model coverage and state semantics

[Coverage matrix](../experiments/FOUNDATION-MODEL-GATE004/COVERAGE_MATRIX.csv)
separates inherited head32/H2 from new head64/H8, projected strided tensors,
None/zero/reset states, conv histories, global attention and full-model gradients.
All new GPU combinations remain NOT_TESTED. No exact specialization is assumed
reusable solely because its kernel name or architecture matches.

Right-padding uses neutral GDN updates and valid-history gathering plus GQA masks;
zero-length rows and continuation are tested on small CPU models. Arbitrary
packed cu_seqlens/asynchronous within-call reset is not exposed, though official
FLA has a packed API. It is UNSUPPORTED rather than PASS. Document isolation is
per-row reset at call boundaries or synchronous splits. Old KV storage remains
physically present after reset and is masked; no memory-release claim. Padded
last_only is rejected explicitly; selecting the physical last token is not last
valid-token selection. Shared GQA with explicit masks selects Math on CUDA in
current canonical code, not Flash; future timing must distinguish these paths.

## CPU results and first unresolved numerical blocker

New unit/regression31PASS10.00s; fresh entrypoint/supervisor12PASS27.60s. These
are scoped suites, not an unqualified all-repository green result. Historical
nine phase/import FAILs and40fork warnings remain unchanged in prior evidence.

Actual fresh-worker integration003: tiny A and B PASS,14.867542225s, owned[],
cleanup_errors[]. Covers full/31+33+1/token, suffix causality, prefill+continuation,
position offsets, save/restore, padding+zero row+resume, batch/doc isolation,
causal CE, all-parameter finite connectivity, and selected own-reference gradients.
Reference uses explicit double-accumulated attention and independent triangular
GDN, sharing projections/norms. It is not an independently rewritten entire model
or a pure FP64 whole-model oracle; original gates/RoPE retain FP32 semantics.

Actual scale-S CPU trial: A short B1T9 checks PASS. B stops at full/token:

- max absolute logit difference **3.7550926208496094e-5**;
- relativeL2 **1.4856091007979688e-5**;
-36/294912elements violate initial atol2e-5,rtol2e-4 criterion.

The independent reviewer reproduced the exact numbers using original frozen
FoundationLM and same weight SHA f850d2c92ab32ee67816d18bb5e458dee2ca10a890320d83f63c0adb11e2ea6d.
This excludes the new adapter as the cause for this contrast. FP64-tensor path
with original mixed FP32 gates/RoPE reduces maxabs to1.1013537887238911e-7,
relativeL2 4.47084300540479e-8. Evidence is consistent with finite-precision
accumulation; it does not isolate the exact GEMM/conv/norm source or justify
changing the threshold. Per-layer, full/token/state tensor witnesses are saved
under SCALE_S_B_ROUNDOFF_DIAGNOSIS_002.*.
The first S trial only saved full logits plus assertion, not token logits;
new diagnostic witnesses are separate, not a retroactive repair.

Full-scale CPU BF16 calibration on identical quantized weights, promoted FP32
own-reference arithmetic, standard CE, no optimizer:

| Diagnostic | A | B |
|---|---:|---:|
| Logits relativeL2 |.01003715732|.08744245242|
| Logits maxabs |.02073740959|.23980110884|
| CE / reference CE |10.47098541 /10.47469234|10.26688862 /10.28646183|
| Largest selected gradient relativeL2 |.01728308001|.34456367717|
| All parameter gradients connected/finite |yes|yes|

B draft logitrelativeL2 .05 and selectedgradientrelativeL2 .15 are exceeded.
Those targets are NOT accepted GPU tolerances, and no GPU operator error is
measured here. This is end-to-end activation/arithmetic rounding, not input weight
quantization mismatch; weights are identical after quantization. No comparison
of A's logits to B's and no inference about language quality.

Preserved harness failures: initial one-worker supervisor admission stopped before
B; new ordered admission fixes this without modifying the old supervisor. An
intentional missing-gradient test stops B after A and preserves the primary
exception/owned cleanup. Initial layout import guard failed: controlled CPU meta
construction lazily imports installed Triton Python, CUDA remains uninitialized,
FLA absent. The002 ledger avoids that meta call. No JIT/kernel/cache mutation;
do not claim zero Triton imports across all CPU tooling. Initial CRLF CSV diff
warnings retained; scoped Git attributes accept standard CSV CRLF without
normalizing raw bytes or suppressing ordinary whitespace errors.

## Gradient qualification plan

Future B1T65 causal CE, all parameter group norms, finite/global norm, used-row
embedding/head nonzero signals. Unused embedding rows can be zero. Compare own
weights/tokens against CPU selected embedding/head/norms/FFN/GQA and GDN q,a,b,
A_log,dt_bias; preserve coordinate/full-failure witnesses. Connectivity is not
full numerical qualification of all parameters. Actual CPU BF16 calibration
supplies finite connectivity and selected rounding errors; it does not pass GPU
gradient comparisons. No optimizer, changed weights or pretraining occurred.

## Resources and future benchmark design

Allocated planning maxima over proposed cells: A858305600B(818.544MiB),
B1184002560B(1129.153MiB). Parameters/native-dtype gradients, activations,
logits/loss, masked attention, GDN chunks, transient KV duplication, state/conv,
64MiB workspace,256MiB autotune L2 and256MiB safety are itemized in
[memory CSV](../results/foundation_model_gate004/preparation/MEMORY_ESTIMATES.csv).
These are scenarios, not measured GPU peaks or upper bounds.

Draft allocated cap2147483648B, nativefree floor1073741824B, reserved slack256MiB,
nonallocator context/library slack256MiB, future intakefloor3758096384B(3.5GiB).
At B1 each token KV is A6144B/B1536B; B adds1179648B FP32matrix+82944B conv.
State/logical bookkeeping and unique underlying storage are recorded separately.
Native CUDAfree/reserved/allocated must be sampled independently, before asserts.

Proposed time2400whole/2280cooperative/2300work/2370cleanup,1100work/arm maximum,
one sequential A then B in independent owned processes. This is NOT approved
or demonstrated sufficient. Historical BF16 compiler-call mean cold1.331s and
max6.679s versus earlier FP32 WY64.4s inform declared proxy scenarios:
373.147s optimistic,1695.832s conditional,26420s conservative (not an upper bound).
Assumed100/200/400 new calls are scenario inputs, NOT discovered specialization
counts. Head64/null-state/length/autotune and SDPA/cuDNN start costs remain unknown;
fit in2400s is NOT_JUSTIFIED. No GPU clock/free/latency estimates presented as measurements.

Future benchmark: B1contexts33/65/129/257/1025; B2context257, each8fixed decode
tokens,2warmups+5repeats, same precision/data/timing policy. Separate cold compilation,
warm prefill, decode, forward/backward; sync CUDAevent+wall, tok/s, peakallocated/
reserved/nativefree and real KV/state bytes. Compiler calls inside measured cells
invalidate warm classification. CV>.15 or p95/p50>1.5 => performance inconclusive,
no extra repeats. Optional concurrent telemetry independent of numerical checks;
no energy-efficiency claims. Runtime for this GPU matrix is deliberately not enabled.

## Cache, independent decision and manifest

Source BF16cache136completegroups/20autotunes/1109files unchanged. New private
seed136groups/20autotunes/1108files,136index child paths relocated; one cuda_utils
helper.so excluded. All child binaries/IR/PTX belong to verified complete groups;
no orphan intermediate is admitted. Exact specialization/CUBIN/meta/warps/stages/
autotune keys retained. Completed binary != selected runtime kernel != correct
model operation. No automatic head64 reuse qualification.

Independent source-bound review and final design manifest are linked in
`experiments/FOUNDATION-MODEL-GATE004/PRE_RUN_REVIEW.json` and
`EXECUTION_MANIFEST.json`. The latter records NO-GO_PRE_RUN, no runnable command
and no authorization. Manifest SHA256:
`6659ec1302ba3a303fcb176822792ea28ed95c29966e266118b17532d14e60e7`. It is a
frozen blocked design manifest, not an owner execution request.

## GPT-6 handoff

A/B exact69,744,640/68,693,584; architecture intact, CPU integration prepared.
31CPU+12fresh lifecycle/entry tests PASS; tinyactualA/B PASS. FullS-A shortPASS,
fullS-B streamingFAIL36elements/max3.7551e-5; samefailure independently reproduced
in oldmodel, no tolerance relaxation. CPU B BF16 logitrelL2 .08744/selectedgrad
.34456 materially exceeds draft targets. No GPU/JIT/optimizer/training occurred.
PrimitiveGO retained; modelGPU NOT_TESTED, designGO_ONLY/pre-runNO-GO. Next is
CPU precision/source-of-error study and revised resource/specialization bounds,
not a campaign approval or full-model training.
