# Foundation — next decision after gate001

Gate001: **NO-GO at CUDA memory intake**. A/B CPU implementation is available;
optimized execution and comparative performance are unresolved. Preserve
[the negative result](FOUNDATION_ENGINEERING_GATE_001.md). Do not train or scale
either model from this handoff, and do not infer that B is slower or incompatible.

1. **Next recommended question:** why does CUDA report <5120MiB free immediately
   after initialization while the parent NVIDIA query reports5920MiB? A new tiny
   diagnostic should log monotonic timestamps,actual free/total bytes,driver/runtime
   versions,torch allocated/reserved and process/module state before any assertion.
   Separate cold initialization from model/library loading. Do not infer the cause
   from a later empty process list. This is a proposed new bounded GPU task, not
   executed or implicitly authorized by the unused time in gate001.
2. **Decision after that evidence:** if the fixed memory requirement can be met,
   propose a new kernel-first freeze. If not, decide explicitly whether a revised
   memory contract is safe or whether A/B qualification needs another environment.
   A threshold change must be justified by observed initialization overhead and
   workload estimates; retain this failed5120MiB contract as written.
3. **Only then** verify one official generic-Triton GDN primitive on SM89 against
   the CPU oracle,including nonzero state/gradients and recorded BF16 tolerances.
   Do not install a different runtime or rescue failures with a Python scan.
   Once correct,qualify complete model streaming,then the paired timing matrix.
4. **Only after engineering GO** propose a small natural-language learning pilot
   with a real shared tokenizer,matched data/tokens,measured compute and explicit
   cost/quality endpoints. Synthetic inference correctness is not LM capability.

Potential later serving improvements—preallocated KV,in-place inference state,
compiled surrounding layers—need their own correctness tests and before/after
measurement. Current functional cache overhead must remain in any reported timing.
Do not call lower KV payload an observed speed/energy win.

**Current decision:** A remains mandatory baseline and viable fallback family;
B remains the preferred candidate for qualification,not an earned winner;
C-MoE and other extra mechanisms remain deferred. No new MQAR series is proposed.


---

## Versioned addition002 — 2026-11-19: CUDA readiness diagnostic

[Diagnostic002](FOUNDATION_CUDA_DIAGNOSTIC_002.md) completed three fresh processes
in16.474064291s. CUDAfree5072MiB exact,total6140.5MiB;allocator0/0. Native
driver/runtime agree with torch. NVIDIAfree5920MiB before firstmem_get_info,
5840MiB after it,5920MiB afterexit;paired APIgap768MiB. All3miss old5120minimum
by48MiB. The80MiB externalstagechange is observable;the underlying mechanism
behind the768MiB discrepancy remains unresolved. Empty WSL process queries are
not reliable isolation evidence. No model/FLA/Triton/JIT/training or largeallocation.

This completes the previously proposed observability diagnostic. Oldgate001
NO-GO remains unchanged. See [intakeproposal](CUDA_INTAKE_OBSERVABILITY_PROPOSAL_002.md):
exactbytes beforethreshold,distinct readiness/limit/OOM statuses,and owned-group
cleanup. No patch to oldgate/model source was applied.

Next: GO_DESIGN_ONLY for a new small primitive-level kernel qualification,with
its own justified memory cap/headroom and prospective freeze. Test one vetted
GDN operator against CPU oracle before fullmodels. Current5072MiB does not meet
the old5120rule,but is not evidence that small kernels or A/B cannot fit. Do not
round it up,quietlylower the oldthreshold,automaticallyrepeatgate001 or train.
A remains requiredbaseline,B unqualifiedcandidate,C deferred.

The owner's new [strategic direction](GENESIS_STRATEGIC_DIRECTION_001.md) is retained:
Core +Training Factory +Intelligence System,with useful measured capability per
compute as the objective. After engineering qualification,prioritize real-text
A/B quality,data/tokenizer and evaluation;not another primary MQAR series.
