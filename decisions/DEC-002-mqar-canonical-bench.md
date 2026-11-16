# DEC-002: canonical MQAR bench and legacy preservation

Decision: accepted for the owner's new bounded four-model task. New behavior
lives in `src/genesis/memory_models.py` and its component/data/runtime modules.
Both CLI wrappers and checkpoint replay call these implementations. Legacy GL0
and the earlier single-query EXP-001 remain reproducible, not silently upgraded.

Alternatives: mutate the old four-model classes (would invalidate prior evidence
and their GRU comparison); copy an official optimized implementation (different
dependencies, license and performance object); build a small independent
equation-based reference (chosen for falsifiability and laptop feasibility).

Common state width192/layers2; adjust real FFN widths, not dummy parameters,
to approximately1.1M. That changes FFN capacity and is disclosed. Full/chunk/token
API carries state explicitly; matrices float32; attention uses RoPE and automatic
SDPA. A bounded window stores cloned tail tensors to release backing storage.

The independent grammar oracle lives outside the generator module. Raw data
and final checkpoints precede metric interpretation. No external services,
datasets, additional packages or custom CUDA kernels.

Reversal cost LOW: leave frozen reference intact, create a separately named
candidate/protocol if measured limitations justify optimized kernels or an
official baseline. Kill condition: incorrect cache/causality/math or data leakage
blocks pilot; unlearned recall blocks architecture-advantage conclusions.
