# FOUNDATION FP32 JIT CACHE AUDIT 004

2026-11-23. **GO_DESIGN_ONLY. CPU-only saved-artifact/static-source audit.**
No GPU observation, CUDA call, NVIDIA query, ML package import, compilation,
cache mutation, training or retry was performed. No GPU numerical PASS follows
from this audit. FP32 backward/gradients remain NOT_TESTED; primitive PARTIAL;
BF16 NOT_TESTED. Full A/B model qualification remains blocked.

## Decision and evidence boundary

The 003 cache is structurally intact and can seed a prospective private cache
under unchanged dependencies/source/options. It does **not** prove completed
backward, completed WY autotuning or guaranteed disk hits in a new process.
Completion under the original 300s contract is **NOT JUSTIFIED** as a reproducible
bound. A separately approved 600s ceiling is proposed below; it is a planning
limit with stop/cleanup rules, not a guarantee or authorization to run.

Base HEAD `5e3f11a9a3c51151996c2d2ae63a70220e66abd6`; branch
`research/fp32-backward-jit-cache-audit-004`. Historical003 source
`8e547fad5c380a0380c71c64f7ef2c7b0e17cee8`, execution `af08adc`, raw `68d6750`.
[Input snapshot](../results/foundation_fp32_jit_cache_audit_004/INPUT_STATE.json)
binds 1323 frozen tracked files and the three append-only live documents.
[Machine audit](../results/foundation_fp32_jit_cache_audit_004/run002/AUDIT.json)
is the current derivation; the earlier run001 is retained as a preliminary CPU
output from the initial instrument version, not a GPU campaign or exact-source
reproduction claim. No previous claim, results, source or cache was overwritten.

## Integrity and environment provenance

| Manifest | Verified files |
|---|---:|
| Current tracked frozen files |1323|
| Historical003 preserved files |1186|
|003 source-bound pre-run map |194|
|003 raw |19|
| A002 raw |482|
| Original A002 cache |462|
| Private001 cache |456|
| Private002 actual cache |457|
| Private003 post-cache inventory |549|

All SHA256 checks pass. Counts overlap; they are not independent experiments.
Current private003 file membership equals the saved inventory. Existing source,
fixtures, objective, beta ranges, tolerances, claims and checkpoints are unchanged.
Live handoffs retain their entire previous text verbatim.

FLA0.6.0 wheel SHA256
`b0708b70e0b119cd58a0a5146ea56cb175cef6ed969d8ac60267e3e077ce3ebd`;
405 wheel/RECORD entries match extracted files. Einops0.8.2 wheel SHA256
`54058201ac7087911181bfec4af6091bb59380360f069276601256a76af08193`;
31 entries match. Five previously reviewed upstream FLA source byte matches
revalidated. Official revision `413ad2c655ece57b94bc9ddc51fdbd43cf09d984` is inherited
from that frozen review, not newly fetched from the Internet.

Dist-info reports Torch2.13.0, Triton3.7.1, NumPy2.5.4; Torch version.py confirms
`2.13.0+cu130`. Inspected Triton compiler/autotuner/cache sources and Torch version
text match installed RECORDs. Installed RECORD integrity is not an independently
signed wheel or proof of every installed native-library byte. All inspected
source hashes are recorded. No dependencies were imported or changed.

Historical GPU evidence: RTX4050 Laptop, SM89, UUID
`462b4d1e-8acd-8721-7759-470ae5e4bc33`; native Driver API13010/runtime13000;
NVIDIA driver-release591.62. This audit does not probe present hardware or claim
that it is currently available. All67 compiler metadata records target CUDA89 /
sm89 / Triton3.7.1 / TRITON_F32_DEFAULT=ieee. Metadata also retains
default_dot_input_precision=tf32; these are different recorded fields, not a new
claim about every instruction's effective precision. IR and frozen numerical
comparison, not a default-field label, determine numerical qualification.

## Complete cache matrix

[67-row CSV](../results/foundation_fp32_jit_cache_audit_004/run002/CACHE_MATRIX.csv),
[full metadata/IR signatures/file hashes](../results/foundation_fp32_jit_cache_audit_004/run002/CACHE_MATRIX.json),
[autotune keys/configurations/timings](../results/foundation_fp32_jit_cache_audit_004/run002/AUTOTUNE_MATRIX.json).

| Kernel family | Complete groups |
|---|---:|
| fwd h_blockdim64 |16|
| bwd dqkwg |9|
| recompute_w_u fwd |9|
| bwd dv_local |9|
| fwd kkt_solve |6|
| bwd dhu_blockdim64 |4|
| prepare_wy_repr_bwd |4|
| scalar local cumsum |4|
| fused recurrent fwd |3|
| chunk fwd o |3|
| **Total** |**67**|

Every group has seven child artifacts plus its group index: source/TTIR/TTGIR/
LLIR/PTX/CUBIN/metadata. All469 absolute child paths resolve to their matching
private003 directory members and match saved SHA256. No child path points into
the old cache. Source debug locations and libdevice paths are separate references
to canonical package files; their paths/content hashes are recorded, not rewritten.
The `.source` file is lowered MLIR, **not original Python source**.

Metadata specialization hashes match the base32 directory names. All original
56 group identities remain; set difference gives **11 new groups**. All11 match
003 COLD_MISS kernel name, specialization hash and returned CUBIN SHA256 exactly.
Ten other groups have exact003 inherited-return evidence. The other46 have
archived A002 seed provenance, **not an individually hash-bound A002 compiler
return**: A002's56 compiler_end records save duration without kernel/hash. This
observability gap cannot be reconstructed as fact from ordering alone.

The matrix records pointer dtypes (FP32), lowered signatures, folded IR constants,
warps/stages, target/options, source paths/hashes and external libraries. The
original ASTSource argument signature/constexpr map and complete frontend cache
key were not retained; an opaque SHA cannot be inverted into those fields.
Named autotune keys and frozen fixture/call establish some values independently;
unrecoverable ones remain explicitly unknown. T is deliberately dynamic in
applicable kernels (`do_not_specialize=['T']`); a binary is not uniquely T64.
Inherited A002 groups also cover other sequence lengths. The next intended call
remains B1/T64/H2/K32/V32, FP32, chunk64, nonzero h0, state_v_first=False,
scale1, output_final_state=True, optional variable-length inputs absent, internal
QK normalization/beta sigmoid/negative-eigenvalue transform disabled. Beta values
are supplied externally in the original two ranges. Value changes alone normally
reuse pointer specializations; flags, strides, modes and source changes may not.

Byte-identical CUBINs occur under different specialization hashes. Preserve each
complete per-hash group; deduplication by binary SHA alone would lose lookup keys.
No current cache was copied or modified by this audit.

## Binary, autotune selection and launch are different evidence

Nine persisted autotune JSONs include full declared tuning key and candidate
timings. Selection is Triton's lexicographic minimum of the timing vectors.
The nine-candidate dqkwg result selects **8warps/4stages**. These files establish
completed tuning results for their exact keys, not every future key, every runtime
flag, or an independently logged final kernel launch.

There is **no WY backward autotune JSON**. Four complete WY binaries therefore
do not skip all six WY benchmark candidates automatically. `compiler_return`
observes compilation/loading, not final selected launch or successful backward.
Two fwd-h tuning files share printed tuning-key values but differ in stored
configuration lists; they must not be merged based on the key array alone.

Static evidence: Triton runtime/autotuner.py:170–210 constructs disk keys from
Triton identity, backend hash, function cache key, invalidating environment,
tuning key and configuration list; :206–255 chooses and then invokes the selected
configuration. FLA ops/utils/cache.py:367–378 with FLA_CACHE_MODE=disabled bypasses
FLA's config shortcut but still calls Triton Autotuner.run. FLA utils/env.py:26,
:111–112 defaults FLA_CACHE_RESULTS=1 and enables supported disk result caching.
Exact environment/source equality is required; caches are not reusable merely
because shape names match. In-memory JIT hits may not call the compiler observer.

## Incomplete call and remaining execution path

Four excluded files: one CUDA helper `.so` (not a GDN CUBIN group) and three partial
WY artifacts in `O7KN2P4T65P7G7MIKLM4Q2Q4PK6BBE2JQSFKWVSEPSZOZFWM4GVQ`.
That directory contains only `.source/.ttir/.ttgir`: no metadata, PTX, LLIR, CUBIN
or compiler group. TTGIR directly records four warps and CUDA89. Stage3 is an
**order-based inference**, not recorded metadata. The last compiler_begin also
does not save kernel name/arguments/hash; linking that event to this partial
directory is strong source/order inference, not exact logged identity.

FLA wy_fast.py:21–22,:113–123 defines six SM89 WY candidates:
warps{2,4} × stages{2,3,4}, iterated in that order. Complete metadata supports
(2,2),(2,3),(2,4),(4,2). Expected incomplete (4,3), unvisited (4,4).
The last begin was273.886518808s from entry, censored roughly6.1s later at cutoff.
It is not a completed compilation measurement. No prior spent time is credited
toward a future compilation: compiler.py:260–285 requires a complete metadata
group for a disk hit and :315–346 rebuilds lowering stages on a normal miss.

[Remaining-path matrix](../results/foundation_fp32_jit_cache_audit_004/run002/REMAINING_PATH.json):

| Remaining work | Complete binary / autotune status | Cost evidence |
|---|---|---|
| WY(4,3), WY(4,4) |0 complete; six-candidate tuning unfinished |Four related WY compile timings only|
| Reverse scalar cumsum warps1/2/4/8 |0 reverse binaries or tuning result |No exact reverse cold compile measurement|
| Torch dk.add_, dg.add_, objective/autograd |Not covered by this FLA compiler observer |Not isolated|
| Six gradients, both CPU oracles, both repeats, both beta regimes |No gradient witnesses; same-value-independent specialization expected, not proven |No measured completion time|
| Lifetime final allocated/reserved/native free |Not reached |Only pre-backward samples|
|2warmup+5timing samples ×2operations ×2regimes |Not reached; no_grad/gradient-mode keys may differ |Unknown steady latency|

After WY, chunk.py:244–246 adds dk/dg and unconditionally invokes reverse local
cumsum. cumsum.py:25–33 defines four candidates, with REVERSE in the tuning key.
All four cached scalar-cumsum TTIR scans explicitly have reverse=false. Thus the
unchanged visited path expects **at least six missing candidate configurations**,
conditional on no pruning/key changes; that is not an upper bound on future
compilations. Later pointwise operations, optional paths, strides or timing mode
may require other specializations. Absence from a log is not proof of no need.
The no-gate-in-kernel call excludes optional gdn_gate_bwd under unchanged flags.

The original worker's six gradient names are q,k,v,log_alpha,beta,initial_state.
It requires4 completed backwards (2regimes×2repeats),48 gradient-oracle comparisons
(4×2oracles×6),16 output/state-oracle comparisons and12 repeat-gradient checks.
It also emits48 norm checks (duplicated across oracles). No GPU gradient was saved.
Both CPU oracles remain frozen FP64 references; no new Torch load/recomputation
was performed here. Existing FP32 forward comparisons are inherited evidence.

## Resource model: measurements versus assumptions

[Exact estimates and components](../results/foundation_fp32_jit_cache_audit_004/run002/RESOURCE_ESTIMATE.json).

| Observation | Saved measured value |
|---|---:|
| A00256 completed compiler calls |243.619205198s|
|00321 completed compiler returns |254.939714875s|
|00310 inherited return calls |0.080230654s|
|00311 cold calls |254.859484221s|
| Four cold WY calls |58.414623256 /63.352159374 /64.449109258 /24.668024045s|
| Seven other cold calls |43.975568288s total|

003's21 specialization hashes produced13 unique returned binary hashes. Those
are compile/load wall times, not GPU kernel latency. A002 outer280.96s and003
outer281.18s leave residual37.340794802s/26.240285125s after completed compiler
calls. Residual includes unfinished compilation, runtime, imports, parent and
observation; it is **not pure measured supervisor overhead**.

Model: `T = 2*cWY + 4*cReverseProxy + autotuning + runtime/oracles/memory/timing
+ startup/cache-load/cleanup + unknown allowance`.

| Scenario |2WY|4reverse proxies|Tuning|Runtime etc.|Startup/cleanup|Unknown|Total|
|---|---:|---:|---:|---:|---:|---:|---:|
| Optimistic |49.336|11.413|5|5|15|0|85.749s|
| Evidence-based conditional |121.767|21.994|20|15|30|0|208.761s|
| Conservative planning scenario |257.796|61.800|40|30|60|120|569.597s|

WY per-candidate proxies are observed min/median/2×max. Reverse per-candidate
proxies use min/median/max of the **seven other cold kernels**, not measurements
of reverse cumsum. Every noncompiler allowance and the120s unknown allowance
is an explicit planning choice. Optimistic/conditional zero unknown allowance
means “assume no extra”, not “prove no extra”. The conservative scenario is
**not a statistical upper bound**, and unknown work is not finitely bounded by
the saved evidence. The disproved130–170s estimate is not reused as evidence.

Static memory remains82944B live payload +1114112B modelled workspace/adjoints +
268435456B autotuner L2flush +134217728B reserve = **403850240B (385.142MiB)**.
Against536870912B additional allocated cap, estimated margin133020672B
(126.858MiB). Guard must still require1073741824B CUDAfree. Allocated is not
reserved or total device memory. CUBIN count/size does not establish autotuner
or backward peak. Pre-backward173568B allocated/2097152B reserved is not a
lifetime peak; final native free remains unknown. No new memory assertion PASS.

### Alternative prospective contract — approval required, no execution

Propose **600s whole wall ceiling**, same512MiB additional allocated and1024MiB
minimum native CUDAfree, same original full FP32 matrix/tolerances/fixtures/loss,
one attempt/no retries.600 exceeds the conditional conservative569.597s scenario
by30.403s, but does not guarantee completion. A negative/timeout result remains
valid and must be preserved. This is a bounded next measurement, not “ready GO”.

Before any execution: create new experiment/branch/config/claim; freeze source
and complete-cache relocation manifest; do not copy the partial group/helper as
GDN binary evidence; rewrite only new private-copy group child paths. Preserve
all per-hash groups and exact autotune-directory keys. Reverify dependencies,
source hash/target/dtype/options and each copied file; never edit originals.
Budget from actual campaign entry including child startup/commands/cleanup.
Proposed prospective scheduling: work cutoff570s, cleanup settled by590s,
hard ceiling600s; cooperative checks must reserve cleanup headroom. These are
new proposed limits, not edits to any frozen300s protocol. CPU-mock/review must
validate deadlines before owner-approved execution. Monitor native CUDAfree,
allocated and reserved separately; stop first true blocker. External telemetry
stays optional and cannot erase numerical outcomes. Keep the single-native-thread
supervisor guard and ownership checks established in003. No tolerance relaxation,
kernel edit, BF16, model A/B or training is included.

## Validation and independent review

New stdlib-only audit checks manifests, group children, target/hash identities,
return witnesses, partial files, dependency wheel/RECORD/source integrity and
resource arithmetic. Tests include deliberately changed binary bytes, stale
absolute child paths, unsafe manifest traversal, complete fresh-process audit,
and refusal to overwrite results. The normal full suite imports ML modules and
contains optimizer/inference tests; it was not rerun during this artifact-only
task. Frozen tests are untouched. Exact test output and reviewer/source bindings
are in the audit results directory. Independent read-only review must pass
before final handoff; its record is separate from GPU PASS_PRE_RUN authorization.

## GPT-6 handoff

GO_DESIGN_ONLY:67 complete/11new groups and all469 child paths verified; no GPU
run or ML import. Four WY candidates complete, two expected missing, reverse
cumsum four candidates unvisited. Last pending call identity/stages partly
inferred, not invented.21compiler returns254.939714875s; four WY alone210.883915933s.
300s reproducible completion NOT_JUSTIFIED. Conditional85.749/208.761/569.597s
scenarios; proposed600s cap requires explicit owner approval and new frozen
source-bound pre-run review. Gradients/final memory/steady timing remain unknown;
primitivePARTIAL/BF16NOT_TESTED. No full A/B model gate yet.
