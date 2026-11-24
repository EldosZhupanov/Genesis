# FP32 BACKWARD005 — result and next decision, 2026-11-24

FP32 qualification PASS, independent CPU audit PASS. One authorized run consumed.
See FOUNDATION_FP32_BACKWARD_005.md and immutable raw commit e7ec2af.
Whole83.631s, peakallocated256.30078125MiB, nativefree minimum4448MiB.
Bothbeta/tworepeat/sixgradient/twoFP64oracle checks completed within original tolerances.

OVERALL_PRIMITIVE_GATE PARTIAL; BF16 NOT_TESTED. No GPU retry/resume permitted.
A002 and003 evidence remains immutable. No full model A/B readiness claim.

Recommended next scope: CPU-only prospective BF16 gate design; separate source-bound
review and explicit owner authorization before any execution. Preserve FP32 source,
fixture/objective/tolerances and original/private caches; review new completed groups
before creating another private seed. Estimate fresh BF16 specializations and
allocator/nativefree costs without assuming FP32 cache coverage.

Before model Gate004: independently qualify BF16 forward/backward, then propose full
A/B streaming/state/KV/padding/reset/equivalence and bounded performance protocol.
No automatic Gate004, optimizer/training, cloud, extra seeds or push.

Engineering debt: immutable preparation tests assume no claim and exact pre-JIT
cache membership; combined old test imports Torch before a stdlib-only assertion.
Retain their nine post-run FAILs; design a new hermetic phase-aware suite without
rewriting frozen tests. Forty historical fork warnings remain; actual005 parent
single-thread prerequisite/owned cleanup passed. CPU-only result auditor eight
meaningful controls PASS. Full CPU suite is not claimed green.
