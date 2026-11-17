# Current state — 2026-11-17

FOUNDATION ARCHITECTURE SELECTION completed; no new training authorized/run.
Branch research/foundation-architecture-selection from clean b9ffc32; no push.
Read research/FOUNDATION_DECISION.md, research/FOUNDATION_ARCHITECTURE_REVIEW.md,
research/FOUNDATION_EVIDENCE_MATRIX.csv, architectures/GENESIS_FOUNDATION_SPEC.md,
results/foundation_selection_001/{README.md,VERIFICATION.json,FINAL_REVIEW.json,
FINAL_REVIEW_FORMAT_AMENDMENT.json}.

Decision: B (3GDN:1global-GQA,denseFFN) is target family for qualification;
A-GQA mandatory engineering baseline/fallback; C-MoE deferred. This is a proposed
variant, not OLMo checkpoint replication or earned GENESIS quality/speed advantage.
Global layers retain O(N) KV; original OLMo is MHA/DroPE, not our GQA/RoPE.
Source revisions/config/license facts and55claim rows retained. All7papers read;
6HFcards/configs and11officialrepos inspected;no weights/datasets downloaded.
Custom weight licenses differ from permissive kernel licenses.

Frozen analytical calculator eabd91c;12A/B/C scales checked by formula andtorch
meta shapes, no forward/optimizer/GPU in calculator. CPU/meta interval0.127431096s;
independent replay numericalJSONbyte-identical. No measured foundationmodel GPU
speed/memory/quality; all FLOPs/memory are estimates with declared assumptions.
OLMo/KimiLinear/DeepSeek source counts matchHF;Nemo main+MTP identity checked,
20,992F32routerbuffers excludedfromlearnedtotal;QwenMTPsplit unresolved;K3packed
logicalcount not reconstructed. OLMo stable-eager serving penalty and KimiFig7
versusprose speeddiscrepancies retained,not smoothed into favorable claims.

LocalRTX4050SM89/6141MiB;WSLRAM8939MiB. S~69M is plausible fit-testscale;
M~360M planning~8GiB training;XL A/B~6.4B persistentAdamW~96GiB beforeacts,
C~13.7Btotal/~6.4Bactive persistent~204GiB. Notmeasuredfitguarantees.
91regressiontestsPASS38.05s,5legacyoptimizercases excluded. Suite includes5old
CUDAforward/backward smoke tests without optimizer updates;calculatorCPUonly.
358protectedhistoricaltrackedfiles unchanged;17newlocaldoclinks resolve.
No newMQARseries, checkpoint edits, architectures trained, kernel packages installed
or push. Prior EXP-001/002/003 results remain valid within recorded scope.

Next recommended gate: separately bounded optimized-kernel/streaming/serving
correctness and real SM89prefill/decode memory/time qualification. No newlearning
or scaling by this handoff. Only if engineering passes, prospectively propose
natural-language A/B study with matcheddata/tokens and measuredcost;not moreMQAR.
