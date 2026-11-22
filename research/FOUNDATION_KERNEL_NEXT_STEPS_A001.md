# After A001 — external observation deadline proposal, not execution permission

2026-11-19. The current campaign is complete as **PARTIAL**. Its exclusive claim
must remain intact. No remaining time authorizes a retry. [Report](FOUNDATION_KERNEL_GATE_003_A001.md).

The installed dependencies,512MiB planning contract and CPU/reference tests did not
fail. The first mandatory NVIDIA query hit its1s timeout before the worker could
start. This is an observability deadline failure; CUDA/GDN suitability unknown.

Proposed A002, **not activated**:

1. Keep512MiB additional allocated,>=1GiB CUDA free,<=300s total, same data/math/
   kernels/tolerances, no training/optimizer/retries. No memory-cap increase needed
   from the existing evidence; actual kernel peaks remain unknown.
2. Increase only the external per-query allowance from1s to3s, clipped by the
   absolute remaining campaign budget. Do not treat the failed A001 as successful
   or silently make external observation optional.
3. Keep execution/cleanup margin: at most2*3s initial observations, hard own-GPU
   group kill288s, <=1s reap and2*3s final observations give a planning end<=295s,
   leaving5s under300. Process launch/scheduling can add latency: make the outer
   supervisor cover initial external child creation too, with owned-process cleanup
   and durable final records. The1s subprocess timeout was not a1s whole-call bound.
4. Before GPU, add CPU parent-path tests for initial-query timeout before Popen and
   successful-observation path; ensure no worker starts on first mandatory failure,
   capture partial stdout/stderr, and test full deadline/cleanup/reconciliation.
5. Freeze a new amendment/config/source, get independent pre-run review, and obtain
   explicit authorization for one **new** campaign. No further GPU calibration or
   automatic retries were performed to prepare this proposal.

A3s query is a reasonable prospective allowance based on the observed deadline
failure and successful short cleanup calls, not a proven fix for the unknown
initial delay. If that next bounded observation fails, retain it and investigate
the driver/WSL observation path under a separately scoped task. Never infer GDN
incompatibility from a missing external observation.

Gate004/model A/B, pretraining, architecture changes and scale remain deferred
until an actual optimized primitive qualification provides the needed evidence.
