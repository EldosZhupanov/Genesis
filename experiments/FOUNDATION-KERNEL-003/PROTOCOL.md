# FOUNDATION-KERNEL-003 — prospective primitive qualification

**DESIGN BLOCKED BEFORE GPU.** Static source inspection found a mandatory256MiB
autotuner buffer, so the proposed256MiB total allocated cap cannot pass. No FLA
import/GPU execution occurred. CONFIG.execution_authorized=false blocks both GPU
entrypoints. The following is a prospective, **unexecuted** test plan. A512MiB
contract is proposed for a separately frozen continuation, not activated here.

Date: 2026-11-19. Owner authorization: bounded operator GPU qualification, 300 s
total wall, no training, no model execution, no push. Freeze this document,
CONFIG.json, CPU witnesses and tools in Git before the first GPU computation.
Amendments require a new record; never adjust tolerances to observed errors.

Question: does the audited official FLA generic Triton GDN implementation execute
correctly on this RTX4050 SM89, within this *new* primitive memory contract?
This is not a quality comparison or an architectural speed claim.

## Source and execution boundary

Theory: [Gated Delta Networks, ICLR2025, v3](https://arxiv.org/abs/2412.06464v3).
Implementation: MIT [FLA v0.6.0](https://github.com/fla-org/flash-linear-attention/tree/413ad2c655ece57b94bc9ddc51fdbd43cf09d984).
Exact wheel, RECORD and five source-file matches are in DEPENDENCY_CHECK.json;
the earlier independent static review remains
../FOUNDATION-ENGINEERING-001/DEPENDENCY_REVIEW.json. Restored the same wheels to
/home/eldos/.cache/genesis/foundation_kernel_003_deps; no package install/update.
Torch2.13.0+cu130/Triton3.7.1/Python3.12.13; lower-bound requirements satisfied,
runtime compatibility still untested. Wheel hashes must match again before import.
No driver/runtime/Torch/Triton updates; no alternate backend or fallback.

Import only inside the watched child after CUDA/SDPA smoke. Disable backend
dispatch, TileLang, Gluon, TMA and fast ops; use fresh per-run Triton cache and
FLA_CACHE_MODE=disabled. The generic source itself explicitly uses TF32 for
some triangular products on compatible hardware; TRITON_F32_DEFAULT=ieee and
Torch TF32=False do not override those source-level instructions.

## Inputs and mathematics

B=1,H=HV=2,K=V=32,T=16,64,128,256; chunk_size=64 (supported:16,32,64).
q,k,v [B,T,H,K/V], state [B,H,K,V], g=log(alpha), beta [B,T,H].
No grouped value heads/variable lengths/internal gate activation in this gate.
q/k normalized on CPU before dtype conversion; scale=1, no second normalization.
FP32 and BF16 q/k/v; g,beta,h0 FP32 in both. Actual quantized inputs are saved.
CPU seeded q/k normals normalized to unit length, v normal*0.25, h0 zero or
normal*0.05. alpha=exp(-uniform[0.001,0.05]); beta uniform[0.1,0.9] or[0.1,1.9].
Same seed per T/regime across state/dtype; counterfactual suffix modifies only v.

Canonical key-by-value recurrence:
D=exp(g)*M; M=D+beta*k*(v-k^T D)^T; o=q^T M.
Pass beta values directly, use_beta_sigmoid_in_kernel=False,
allow_neg_eigval=False. That flag controls **internal** 2*sigmoid, not legality of
precomputed beta>1. No double sigmoid; both regimes exercised with identical API.
initial_state non-null for both zero/nonzero; final_state must be FP32 K-by-V;
output_final_state=False must return None. Recurrent operator is inference-only;
its unimplemented backward is documented, not counted as an implementation bug.
Chunk operator supports q/k/v/g/beta/h0 gradients; differentiate output AND state.

Existing immutable CPU oracles: src/genesis/foundation_gdn.py scan and independent
triangular_chunk(chunk_size=16). CPU preflight compares these in FP64 (1e-10
absolute,1e-9 relative; gradients1e-10/1e-8). GPU comparisons use FP64 computation
on **the same quantized inputs**, separating input rounding from kernel error.
FP32 g/beta remain FP32; BF16 tests are mixed precision, not all-BF16 arithmetic.
No output clipping or tolerance recalibration. Frozen tolerances in CONFIG.json
are elementwise abs(error)<=atol+rtol*abs(reference), require every element finite.
Also log max absolute error, relative L2 and worst normalized tolerance ratio.

FP32 recurrent 2e-5/2e-4; chunk5e-4/3e-3; gradient2e-6/2e-2.
BF16 recurrent4e-3/3e-2; chunk1.5e-2/5e-2; gradient2e-5/8e-2.
These are small-operator engineering tolerances, including FP32/TF32 and reduced
precision accumulation, not universal error guarantees. Repeat outputs require
bitwise identical values (zero tolerance). State axes use non-symmetric random
states and independent oracle, not shape equality alone (K=V here).

## Resource contract and prospective estimates

Additional peak PyTorch allocated <=268435456 bytes; free CUDA >=1073741824 bytes
at intake and measured operation boundaries. Exact free/total/allocated/reserved
and peaks journaled/fsynced **before threshold assertions**. Monitor lifetime peak,
not just end-of-call allocation. Set allocator fraction cap baseline+256MiB.
This does not limit driver/JIT allocations outside PyTorch; free-device headroom
and the owned process/watchdog are additional protections. Continuous free memory
between samples is not observable; do not claim it is proven.

For each T and dtype, CONFIG/preflight INDEX record payload and conservative
workspace estimates. Payload=qkv+two FP32 gates+initial/final FP32 states+output.
Workspace allowance:40 FP32 [B,T,H,K] vectors (copies/adjoints/recomputations),12
FP32 [B,T,H,64] triangular buffers,8 FP32 chunk-state buffers. Additionally the
standard Triton NVIDIA autotune benchmark **requires256MiB** for an L2-flush buffer;
this is allocated by torch.empty while live kernel inputs/workspaces coexist.
Add128MiB unmeasured allocator/autotune allowance. Maximum updated planning
estimate388.51953125MiB at T256FP32. Even without that allowance, the256MiB buffer
plus nonzero live payload proves the original cap insufficient for default cold
autotune. The initial132.51953125MiB estimate omitted this buffer; retained under
preflight/INDEX.json.initial_estimate_omitted_triton_autotune_l2_flush. The
omission was caught statically before freeze or any GPU work, not by a failed run.
Proposed future allocated cap512MiB; keep1GiB free headroom and300s unchanged.
The128MiB is a project allowance, not a source-proven peak. Even512MiB needs
runtime measurement and fresh explicit contract acceptance before execution.
Host compiler RAM and cached cubin/module allocations are distinct from tensor
payload; telemetry and device headroom catch observed pressure. No large reserve
allocation is performed. No retrospective change to Gate001's5120MiB threshold.

## Stage order and failure policy

1. CPU preflight/static hash checks/tests and independent read-only review.
   The final CPU regression excludes all legacy optimizer/CUDA tests explicitly;
   see the report's retained test-selection incident. Legacy availability skip
   decorators can query CUDA during pytest collection without executing kernels.
2. Start one parent campaign clock, log external NVIDIA, spawn own process group.
3. CUDA initialize/exact intake, UUID/capability/native API versions, allocator cap.
4. Small tensor allocation and causal native SDPA; no model.
5. Hash-verify/import FLA, instrument compiler calls without changing source math.
6. FP32 recurrent matrix then FP32 chunk matrix: all16 cases each. For every case
   compare output/state and split-in-half continuation. At T16 also token recurrence,
   suffix causality, exact repeated output and final-state-off interface. Chunk vs
   recurrent output compared explicitly, both states checked against CPU oracle.
7. FP32 chunk gradients at T64/nonzero state for both beta regimes, all6 inputs.
8. Repeat matrix/gradients for BF16. Required32cases/operator+4gradientcases total.
9. Only after correctness passes: performance, two warmups and five repeats per
   operation, each dtype/T on negative-beta nonzero-state case. Recurrent forward,
   chunk prefill, recurrent step, D2H state, and backward excluding forward (but
   including loss construction/autograd overhead). No optimizer.
10. Free/peak snapshots, external NVIDIA after child exit, owned descendant cleanup.

Error/NaN/tolerance/budget/import/compilation failure stops the campaign immediately;
persist witnesses before numerical assertions and retain stderr/traceback/phase.
No retry, no alternate kernel, no automatic budget extension. Cooperative cutoff
280s, parent SIGTERM290s, SIGKILL298s relative to whole-campaign clock. Independent
timers signal own PGID, even if its leader exited; final cleanup before cancelling.
Cold Triton autotune/compilation may take tens to hundreds of seconds; <=300s is
not guaranteed to complete the full matrix. Incompletion is a valid PARTIAL result.
An observed failure is NO-GO. NOT_TESTED never becomes PASS via CPU evidence.

## Timing and reporting

Explicit synchronize before/after host monotonic steady-state intervals; warmup
not included. First invocation wall includes JIT/autotune/runtime setup and actual
execution; separately collect wall time in Triton's compiler.compile call via an
observational wrapper installed before JIT binders are created. Compiler subtotal
is not total cold overhead and excludes parts of autotuning. Record both instead
of attributing all cold wall time to compilation. Performance intervals exclude
witness serialization and CPU oracle. Telemetry every~5s:clocks/temp/power/memory.
No energy claim, no full-Transformer comparison, no extrapolation to model speeds.

Independent CPU audit rehashes frozen sources/data, recomputes outputs/states and
gradients from stored inputs and GPU witnesses, checks statuses/logs/limits. It
cannot independently re-execute GPU within the already consumed single-run budget.

Runtime statuses: CUDA_EXECUTION,FLA_IMPORT,RECURRENT_KERNEL,CHUNK_KERNEL,GRADIENTS,BF16
each PASS/FAIL/NOT_TESTED; MEMORY_BUDGET PASS/FAIL (incomplete observation FAIL,
not proof of OOM); OVERALL GO only complete numerical+timing+resource matrix,
NO-GO on observed error,PARTIAL on time interruption. Current design-only result
uses CUDA_EXECUTION=FAIL for the qualification obligation, with separate
cuda_execution_observed=NOT_TESTED (no claim CUDA malfunctioned),
MEMORY_BUDGET=FAIL_STATIC and normalized MEMORY_BUDGET=FAIL. All FLA/runtime
observations remain NOT_TESTED. FP32 success logged
separately if BF16 later fails. GO qualifies primitive only. Prepare Gate004 design
only at GO; never execute it automatically. Preserve all historical files listed
in PRESERVED_FILES.json, except three explicitly live status/log documents.

## Replay

CPU evidence is replayable; GPU entrypoints currently **refuse execution**.
From a future independently reviewed, approved continuation with the same dependencies:
`.venv/bin/python tools/foundation_kernel003.py run --output /tmp/kernel003-replay`
This is a new GPU campaign and requires a separate authorized budget after run001.
CPU-only checking does not import FLA or call CUDA:
`.venv/bin/python -m pytest -q tests/test_foundation_kernel003.py`.
