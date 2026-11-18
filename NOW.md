# Current state — 2026-11-18

FOUNDATION ENGINEERING GATE001 finished with NO-GO at CUDA intake, not a rejection
of B or evidence of kernel incompatibility. Read:
research/FOUNDATION_ENGINEERING_GATE_001.md,
results/foundation_engineering_001/README.md,
experiments/FOUNDATION-ENGINEERING-001/BUILDER_HANDOFF.md,
research/FOUNDATION_NEXT_STEPS.md and FINAL_REVIEW.json in the result directory.

Branch research/foundation-engineering-gate-001;cleanbase6b41653,no push.
Canonical A/B in src/genesis/foundation.py and foundation_gdn.py.
A-S69,744,640p;B-S68,693,584p,3GDN:1globalGQA,denseFFN. B is 1.5070% smaller;
not compute-matched. CPU110PASS/10excluded30.36s;old optimizer/CUDA cases excluded.
Two mathematical oracles,small-model streaming/causality/reset/padding/state,
gradients and exact meta counts pass. No S forward or optimized GPU correctness.

Original source/protocol511d570;run001parsefailured12af8d. Parser-only prospective
amendment and reduced599s budgetf93b7ce;run002raw/analysisf648e6e. Run002failed
at CUDAmem_get_info free<5120MiB before FLAimport/model allocation. Exactfree/total
bytes missing due to pre-write assertion. InitialNVIDIA5920MiBfree and laterempty
process list cannot identify the cause. RawREFERENCE_ONLY is generic classifier,
not GPU reference execution or optimized support evidence.

Observed parenttotal6.775760917s;no SIGTERM/SIGKILL,model OOM,kernel failure or
numerical discrepancy.0/20timingcells,0GPUcomparisons,0optimizerupdates. Hardware:
RTX4050LaptopSM89/6141MiB,driver591.62,torch2.13.0+cu130,Triton3.7.1. CUDA/runtime
API and dtype/SDPA support not qualified. Vetted fla-core0.6.0/einops0.8.2 isolated
wheels not installed/imported.386previous hashes unchanged;EXP001/002/003 retained.

Next recommended question: independently log exact CUDA free/total,allocator and
initialization stages under a new tiny prospective budget. No automatic retry,
threshold change,new learning,extra seeds or scaling. A remains required baseline,
B target candidate,C deferred. Next GPU task requires its own explicit scope.
