# Current state — 2026-11-22

FOUNDATION-KERNEL-MISSING-001: GO_DESIGN_ONLY, no new GPU campaign.
Read research/FOUNDATION_KERNEL_MISSING_STAGES_001.md and
research/FOUNDATION_KERNEL_MISSING_STAGES_NEXT_STEPS_001.md.
Branch research/foundation-kernel-missing-stages-001, base147f91f.

A002 is preserved as PARTIAL: FP32recurrent/chunk16/16each validated onSM89;
backward/BF16/finalmemory/steadytiming unknown. No A002resume/retry/claimremoval.
New cache audit462files/56completegroups/8autotune/456eligible/6excluded;
FP32backward onlypartialcache, BF16cold. Full minimal T64closure scenario~73new
compiles; historical-mean scenario337.6s vs approved300s. Independent resource
review rejected execution. No PASS_PRE_RUN, no new claim, cache untouched.

CPUpreflight4cases/twooracles/6gradientspass;405/31dependencyrecordspass;
1068oldtrackedprotectedhashes unchanged except3livefiles authorized to update.
First CPUtests28PASS1FAIL(immediatechildstateR); retainrawfailure. Addedbounded
observer test, next30PASS3.54s; independent30PASS3.31s. Oldtests/supervisorunchanged.

Nextproposal: separately approved FP32-only T64two-regime gradient+finalmemory+
warmchunkforward/backward campaign, same512MiB/1024MiB/300s. Estimate~130–170s
not guarantee; requires new launcher/sourcefreeze/review/authorization. BF16still
separate; FP32-onlyPASS is not fullprimitiveGO. Do not run Gate004, train, optimize,
add seeds, cloudjobs or push. A baseline,Bcandidate,Cdeferred.
