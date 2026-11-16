# Current state — 2026-11-17

Active task complete: prior-art/novelty audit before EXP-003.
Branch research/prior-art-novelty-audit, from clean068c33f; no push/training.
Read research/PRIOR_ART_AUDIT.md, research/PRIOR_ART_GPT6.md and GENESIS_STATUS.md.
Source versions/code SHAs/access limits and integrity: research/literature/.

Seven primary papers checked, plus nearest coverage/stability/curriculum/skip
analogues. Generic hybrid, MQAR and held-out-binding learning are known;
Wu2025 AppendixG already excludes10% variable-number pairs. Current Zoology
also has forgetting/compound-key recall. Broad EXP-003 is REPLICATION.
No POTENTIALLY_NEW status awarded. No new architecture implemented.
OpenReview inaccessible; author renamed v2 used. PNAS SI blocked; author
appendix used. External benchmark results not independently reproduced.

EXP-001/002 frozen and unchanged. EXP-002 facts: sameTransformer1,101,888p;
tiny16/16@20steps; fresh primary256/256,querypairs64/64,heldbindings0/78,
overwrittenkey17/64; all900/1280. Freshphase34.393125s,peakallocated99.106MiB.
Only narrow in-domain qualification passed; finaltest consumed; one seed.
Calibration values arm censored365s/exit124; retain INCIDENT_001 and no retry.
67 tests passed before source freeze; no code tests or training rerun in this audit.
70 EXP-001 protected +108 EXP-002 raw hashes,183 tracked frozen paths checked.

Next recommended question: matched binding-support geometry (Q1), starting with
data-design feasibility only. Old K4,4-minus-matching support has no nonisomorphic
degree-matched contrast; larger alphabet needs fresh baseline qualification.
Q2 query-feedback retention and Q3 certified skipping are separate candidates,
not authorized training protocols. If only baseline learning is desired, label
counterfactual/overwrite EXP-003 REPLICATION. Freeze new protocol/data/test first;
fix graceful timeout outside frozenEXP-002 before any future run.
