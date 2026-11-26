# FOUNDATION MODEL GATE004 — CPU design only, 2026-11-26

GO_DESIGN_ONLY / NO-GO_PRE_RUN. No GPU execution or model campaign claim.
Read research/FOUNDATION_MODEL_GATE004_PREPARATION.md and
research/FOUNDATION_MODEL_GATE004_NEXT_STEPS.md. Source freeze c1937285;
359 source hashes /93 CPU evidence files; independent read-only review verified
1744 historical tracked files, old cache1109 and private seed1108 unchanged.
A/B parameters confirmed69,744,640/68,693,584. Architecture intact; new explicit
operator adapter, independent attention/triangular reference and ordered A->B
supervisor prepared. Tiny actual-entrypoint A/B CPU integration PASS;31 regression
and12 fresh entry/lifecycle tests PASS. Historical negative evidence preserved.
Full scale-S A short CPU checks PASS. B full/token FAIL: maxabs3.75509262e-5,
relativeL2 1.4856091e-5,36elements outside initial FP32 criterion. Independent
review reproduced identical failure in original frozen FoundationLM. Mixed-gate
FP64 tensor diagnostic improves error but does not establish exact root cause.
Full-scale CPU BF16 calibration: A/B logit relativeL2 .010037/.087442;
B selected b-gradient relativeL2 .344564. Connected/finite gradients are not
numerical qualification. No threshold relaxation or optimized GPU claim.
Proposed2GiB allocated/1GiB nativefree/2400s is not certified or authorized;
new H8/K64/V64/h0None/length JIT counts remain unbounded. Design manifest
6659ec1302ba3a303fcb176822792ea28ed95c29966e266118b17532d14e60e7
has execution_ready=false, no command, no claim. No GPU permission requested.
NEXT: separate CPU precision/source-of-error study and revised model error/resource
contract before an execution-ready source-bound review. Accepted primitive GO
is unchanged in old scope. No GPU/JIT/optimizer/training/cloud/push.

---

Previous live state retained verbatim below.

# FOUNDATION-BF16-001 — authorized run001 accepted 2026-11-26

BF16 PASS; OVERALL_PRIMITIVE_GATE GO within the frozen small configuration.
Independent read-only numerical/provenance/handoff audits PASS. One authorized
run001 consumed; no retry/resume. Read research/FOUNDATION_BF16_001_RESULT.md and
research/FOUNDATION_BF16_NEXT_STEPS_001_RESULT.md. Immutable raw commit73c6402;
launchHEAD0a178d9, source2a752c8; exact approved manifestSHA
b1957afb0536fc9857bc46b7bd3226f6a5bbf25011d0efcf9151aeb5fe7aa5e0.
Actual RTX4050SM89/FLA0.6.0 generic Triton: mixed qkvBF16/gates+h0FP32,
B1T64H2K32V32/chunk64, two beta regimes/two repeats/six gradients/two FP64 oracles.
Recurrent/chunk/32+32 continuation/backward/finite/dtype/repeatability PASS.
All104 comparisons pass original tolerances; gradient repeats bitwise identical.
Worst gradient relativeL2 .007857744633705, allowance ratio .552995520888832.
Whole118.134s; compiler-call wall83.894s,63cold/2exacthits; no first blocker.
Peak additionalallocated268652544B/reserved270532608B, min/final nativefree
5020581888B. Finalallocated124928B retained; sampled free is not continuous proof.
Six warm timing cells recorded; telemetry PARTIAL and sample variability explicit.
343source/1552history/97CPUevidence/39raw/596oldcache/595private seed unchanged.
New result validator8PASS; scoped CPU regression243PASS5SKIP7DESELECT with40old
warnings, fresh hermetic supervisor19PASS. Old phase failures preserved; no
unqualified whole-suite green claim. FP32005 evidence inherited, never replayed.
NEXT: proposed CPU-only full-model Gate004 design/integration preparation, new
model-specific budgets/protocol/review and separate GPU approval. Full A/B/Gate004
remain NOT_TESTED. No training/optimizer/extra seeds/cloud/push.

---

Previous live status retained verbatim below.

# FOUNDATION-BF16-001 — CPU preparation accepted 2026-11-25

PASS_PRE_RUN, independent read-only source-bound review; no BF16 GPU execution.
Read research/FOUNDATION_BF16_001_PREPARATION.md and FOUNDATION_BF16_NEXT_STEPS_001.md.
Sourcefreeze2a752c85d1f5d8cad63616142eea80c3208bb7bd;343source/1552history/
97CPUevidence hashes. ManifestSHA b1957afb0536fc9857bc46b7bd3226f6a5bbf25011d0efcf9151aeb5fe7aa5e0.
Mixed qkvBF16/gates+h0FP32; B1T64H2K32V32/chunk64,2beta/2repeat/6grad/2FP64refs.
NewCPU19supervisor+10workerPASS; ownedactualentrypointCPU17witness104compare/
24norm4gradientpass6timing/owned[]. All mock scopeexplicit, GPU_BF16 NOT_TESTED.
Cache73groups/11autotunes/596originalfilesunchanged,595privatefiles/511childrefs.
Proposed(notauthorized)1200whole/1170work/1190cleanup/512MiBallocated/1024MiBfree;
conditional975scentral/1931sconservative, no completionpromise. EightoldphaseFAILs
andonecombinedimportFAIL preserved,40oldforkwarnings remain. Phase-scopedCPU
regression235PASS5SKIP7DESELECT,legacy29PASS7DESELECT+freshimport1PASS.
NEXT: separateownerapproval bindingexactmanifest beforeoneBF16campaign. No claim/
run001/actualauthorizationcreated. FP32005 accepted/inheritedPASS, neverreplayed;
primitivePARTIAL. NoGPU/JIT/training/optimizer/modelsA/B/Gate004/cloud/push.

---

Previous live status retained verbatim below.

# FOUNDATION FP32 BACKWARD005 — executed 2026-11-24

FP32 qualification PASS; independent read-only audit PASS. One run001 consumed.
Read research/FOUNDATION_FP32_BACKWARD_005.md and FOUNDATION_FP32_NEXT_STEPS_005_RESULT.md.
LaunchHEAD32c84ace, sourcefreeze5b86069, immutable raw e7ec2af; approved manifest
SHA1d86253a336d2230ce85f94b1335100ea85a512c1e80ec5c878335d31c209320.
Two beta regimes/two repeats/six gradients/twoFP64oracles PASS, both repeats bitwise
same. Worstgradient ratio.31072288226, relativeL2.000946674016; no first blocker.
Whole83.631s; allocated268750848B/reserved270532608B/minnativefree4664066048B.
19compiler calls13hits6cold total50.080s. Operator timings in report, no model claims.
325source/1356history/545seed/549old003cache hashes unchanged. No retry/resume.
CPU result-audit8PASS; preserved broader regression9FAIL from pre-run assumptions/
combined import, documented, not an unqualified suitePASS;40legacyfork warnings.
OVERALL_PRIMITIVE_GATE PARTIAL, BF16 NOT_TESTED. Next: separate CPU-only BF16
prospective design/review and owner approval before execution. No BF16/ Gate004/
modelsA/B/training/optimizer/cloud/push performed or authorized automatically.

---

Previous live status retained verbatim below.

# FOUNDATION FP32 BACKWARD005 — preparation completed 2026-11-24

Independent source-bound PASS_PRE_RUN, source5b86069 (325entries), CPU-only.
See research/FOUNDATION_FP32_BACKWARD_005_PREPARATION.md and NEXT_STEPS_005.
Executionmanifest1d86253a336d2230ce85f94b1335100ea85a512c1e80ec5c878335d31c209320
awaits separateownerapproval; no005GPUclaim/run001 created, configauthorizationfalse.
Newprivate545files67groups9autotunes469childpaths; alloldcache/history preserved.
OriginalFP32scope/tols/loss unchanged. 197unique CPUtests/ PASS,4optimizerdeselected,
1legacyforkwarning retained; independent36supervisor+10workerPASS.
FullCPUentry9witness/76comparison/48norm/4timingcells is MOCK, notGPUevidence.
Pre-freezefinalizer/Gitstartup defects fixed/tested; emergencylogging/ownedterminal
failure scopes explicit. Contract600s/570s/590s/512MiBallocated/1024MiBnativefree.
FP32GPUbackward/gradients/finalmemory/latency NOT_TESTED; primitivePARTIAL;
BF16/Gate004/modelsA/B/training/optimizer/cloud/push remain unapproved.

---

Previous status retained verbatim below.

# FOUNDATION FP32 JIT CACHE AUDIT004 — 2026-11-23

GO_DESIGN_ONLY. Independent saved-file CPU audit; no GPU/ML import/JIT or claim.
67completegroups/11new/469absolutechildpaths verified; all previous cache/claims/
results/checkpoints intact.11new exact003 compiler-return matches;46inherited
cache groups lack per-hash A002return records (not invented). WY autotuning not
complete:2WY variants and4reverse-cumsum candidates expected, laterkeys unknown.
Measured003completedcompiler/cachewall254.939714875s; no backward result exists.
300s reproducible completion NOT_JUSTIFIED. Proposed600s ceiling (same512MiB /
1024MiBfree), explicitly conditional/notauthorized; scenarios85.749/208.761/569.597s.
No numericalGPU PASS. FP32gradients/finalmemory/steadytime unqualified; BF16separate.
See research/FOUNDATION_FP32_JIT_CACHE_AUDIT_004.md and NEXT_STEPS_004; sixstdlib
regressions PASS, independent read-only review PASS. Nextownerdecision: prospective
resourcecontract before new frozenreview/claim; no models/training/Gate004/push.

---

Previous status retained verbatim below.

# FOUNDATION FP32 BACKWARD003 — 2026-11-23

PARTIAL: logger integrated, first backward JIT exceeded work deadline.
Read research/FOUNDATION_FP32_BACKWARD_003.md and
research/FOUNDATION_FP32_NEXT_STEPS_003.md. Branch research/foundation-fp32-backward-003.
Source8e547fa, review/executionaf08adc, immutable raw68d6750; one claim consumed.

Outer281.18s, campaign281.067475s; absolute work cutoff~280s stopped firstbackward.
No GPU gradient tensors, no backward return, no steady timing/final memory.
CUDA intakePASS, cached forward+journal+witness SHA PASS; wholeloggerPARTIAL
(CPUfullmockPASS, laterGPUwitnesscoverageincomplete). SupervisorboundedcleanupPASS,
rawcompletionPARTIAL; owned[]/errors[], cleanup0.241270575s. BF16NOT_TESTED.
21compilerreturns=10verifiedhits+11cold, sum254.939714875s;22ndbegin unfinished.
FourWYbackward variants58.4/63.4/64.4/24.7s disproved130-170s JITestimate.

First block is deadline, not established OOM/JITbug/SM89/numericalfailure.
Oneforwardfile passed bothCPUoracles(maxabs output9.5046e-5/state9.1583e-5).
Saved173568Ballocated/2097152Breserved peak is PRE-BACKWARD, not campaignpeak.
Original002twoFAIL retained; actualmultithreadsignalrace reproduced inoldA002/001,
new003 requires one native parent thread beforetimer/fork. OwnCPU231PASS5SKIP,
4legacyoptimizer tests deselected; independent11supervisor+6workerPASS.

194source/1186history/462originalcache/456private001/457private002/19raw preserved.
New003cache67completegroups(11new)/549files,4excluded; noautomaticreuseapproval.
Next action proposal only: CPUaudit completecache and remainingcost before any
newGPUprotocol/review/explicitauthorization. No retry/BF16/Gate004/models/training/
optimizer/cloud/push. A mandatorybaseline, Bcandidate, Cdeferred.

---

Previous status retained verbatim below.

# FOUNDATION FP32 BACKWARD002 — 2026-11-22

PARTIAL: CUDA-first intake PASS, Python logger failure before backward.
Read research/FOUNDATION_FP32_BACKWARD_002.md and
research/FOUNDATION_FP32_NEXT_STEPS_002.md. Branch research/foundation-fp32-backward-002.
Source132a8bb3, approvald34b3e3, immutable rawa5ed971; one claim consumed.

20.02s outer, one worker, 5 verified inherited CUBIN hits (0.132788847s cache-call
sum, not kernel latency). Native SM89/UUID correct; free5318377472B intake,
5104467968B final; peak allocated173568B/reserved2097152B. MEMORYPARTIAL:
observed forward path within limits, backward/autotune not qualified.
Backward/gradients/steady timing/BF16 NOT_TESTED; overall primitive PARTIAL.
First TypeError duplicate path argument in inherited save->emit->append; raw
phaseFAIL preserved. No numerical/JIT/SM89/OOM failure established.

Historical artifacts/cache unchanged. One orphan forward file passed post-freeze
CPU forensics; journal not backfilled. Independent review admits missing logger
integration pre-run. New logger proposal passes8CPUtests and full-worker CPU mocks;
not installed in frozen002, no GPU retry. Full CPU-suite failures/warnings retained.
Final split-process validation218PASS/5SKIP; fork warnings remain; old tests unchanged.
Next: new version/logger binding and integrated CPU regression, frozen review,
separate explicit campaign authorization. No BF16/models/Gate004/train/push.

---

Previous status retained verbatim below.

# FOUNDATION FP32 BACKWARD001 — 2026-11-22

**PARTIAL before GPUworker; no backward/gradient measurement.**

[Report](research/FOUNDATION_FP32_BACKWARD_001.md),
[protocol](experiments/FOUNDATION-FP32-BACKWARD-001/PROTOCOL.md),
[evidence](results/foundation_fp32_backward_001/README.md),
[next proposal](research/FOUNDATION_FP32_NEXT_STEPS.md).

Sourcebacb5cd, independentPASS_PRE_RUN0228dd8, oneattempt/raw47b7ab4.
MandatorySMIcompletion/observationdeadline hit2.9swindow; valid100byteGPUline
exists butsuccessfulcompletionnotregistered.0workers/0kernels/0witnesses.
Outer8.44s,parent7.110147294s,ownprocessessettled,cleanup[];no retry/push.
FP32forward inheritedA002; FP32backward/gradients/steadytiming/BF16NOT_TESTED,
MEMORYPARTIAL, overallprimitivePARTIAL. NotOOM/unsupportedSM89/JITfailure.

13newCPUtestsPASS2.11s, independent13PASS2.49s; twoCPUoracles/sixgradientsPASS.
1088historical/462oldcache/456private/75source/17rawhashesverified. NativeCUDA
preflightavailableSM89/5072MiBfree is separate from absentcampaignmemorydata.
Need newprospectiveCUDAintake-firstorchestration, decoupleexternaltelemetry;
newreview/explicitcampaignauthorization. NoBF16Gate/modelA/B/Gate004/training.

---

Previous status retained verbatim below.

# FOUNDATION KERNEL MISSING-STAGES001 — 2026-11-22

**GO_DESIGN_ONLY: no new GPU campaign. Cumulative primitive gate stays PARTIAL.**

[Report](research/FOUNDATION_KERNEL_MISSING_STAGES_001.md),
[protocol](experiments/FOUNDATION-KERNEL-MISSING-001/PROTOCOL.md),
[evidence](results/foundation_kernel_missing_001/README.md),
[next proposal](research/FOUNDATION_KERNEL_MISSING_STAGES_NEXT_STEPS_001.md).

A002FP32forward inherited intact. Static cache462files/56completegroups,
8autotune/456eligible/6excluded. BF16cold,FP32backwardpartialcache. Fullremaining
matrix≈73newcompilecandidates; mean-based337.6s vs300s budget, independentreview
rejectsexecution. No cachewrites/copy/claim/GPUworker/training/optimizer/Gate004/push.
CPU4fixtures/twooracles/sixgradientsPASS; dependencies405/31RECORDPASS.
FirstCPUtests28PASS1FAIL retained; boundedobserver added,30PASS3.54s;
independent30PASS3.31s. Oldtest/supervisor unchanged, failurecausalitynotproven.
1068oldtrackedhashes protected. ProposednewFP32-onlycampaign needsnewexplicit
approval andexact-sourcePASS_PRE_RUN; BF16/fullprimitiveGO remainsunresolved.

---

Previous status retained verbatim below.

# FOUNDATION KERNEL003 A001 — 2026-11-19

**PARTIAL: initial external query timeout; GPU worker never launched.**

[Report](research/FOUNDATION_KERNEL_GATE_003_A001.md),
[raw record](results/foundation_kernel_003/A001/run001/README.md),
[next proposal](research/FOUNDATION_KERNEL_NEXT_STEPS_A001.md).

A001512MiB/1GiBfree/300s approved prospectively, frozen source d0fabef after
44CPUtestsPASS and independentPASS_PRE_RUN. Oneattempt ended2.165812110s: initial
SMI1s timeout (observed wholecall1.609547184s) beforeworkercreation. Plannedfinal
external observations succeeded:RTX4050 driver591.62,free5920MiB,51C.
CUDA bytes/allocator/SDPA/FLA/JIT/kernels/gradients/BF16/timingsNOT_TESTED.
No training/optimizer/retry/push inthis task.524historicalhashes intact.
CPU audit verified49frozen sources+10reviewhashes+524protectedfiles;2audit testsPASS.

The observedfailure is a mandatoryobservabilitydeadline,notCUDA/GDNfailure.
A001 claim remainsconsumed; do notuseleftoverbudget. ProposednewA0023squery
allowance withsame512/1024/300 needsnewfreeze/review/explicitcampaignauthorization.
No modelGate004 authorized or launched.

---

Previous status retained verbatim below.

# FOUNDATION KERNEL003 — 2026-11-19

**CONSTRAINT_BLOCKED / NO-GO for256MiB contract; optimized GPU NOT_TESTED.**

[Report](research/FOUNDATION_KERNEL_GATE_003.md),
[prospective protocol](experiments/FOUNDATION-KERNEL-003/PROTOCOL.md),
[evidence](results/foundation_kernel_003/README.md),
[next contract proposal](research/FOUNDATION_KERNEL_NEXT_STEPS.md).

Official generic FLA0.6.0 wheel/hash/extracted sources verified. Default Triton3.7.1
autotuner allocates256MiB L2-flush buffer alongside live tensors: violates proposed
256MiB cap before any GDN compatibility test. Independently confirmed statically.
CPU32cases/24gradienttensors;130testsPASS/10optimizer-CUDAexcluded.471priorfile
hashes preserved. No GPU campaign, FLA import, JIT, optimized kernels or push.

Incident retained: first CPU test filter accidentally ran legacy2AdamWsteps
(0.142310526s CPU job); stopped then reran with proper exclusion. Old checkpoints
unchanged. Legacy pytest collection queried CUDA availability; no kernels followed.

Next proposal512MiB additional allocated,1GiB free headroom,300s unchanged;
NOT activated. Needs new prospective contract and independent instrument review
before one bounded GPU campaign. Do not launch modelGate004/training.

---

Previous status retained verbatim below.

# CUDA diagnostic002 and project direction — 2026-11-19

**COMPLETED: old free-memory readiness failure reproduced in3/3 fresh processes.**

[Full report/GPT-6 summary](research/FOUNDATION_CUDA_DIAGNOSTIC_002.md),
[raw evidence and replay](results/foundation_cuda_diagnostic_002/README.md),
[intake proposal](research/CUDA_INTAKE_OBSERVABILITY_PROPOSAL_002.md),
[owner's strategic direction](research/GENESIS_STRATEGIC_DIRECTION_001.md).

Exact CUDAfree5,318,377,472bytes=5072MiB,total6,438,780,928bytes=6140.5MiB;
allocated/reserved0/0. DirectDriver/Runtime queries agree. NVIDIAfree5920MiB
beforefirstmem_get_info,5840MiB after,5920MiB afterprocess exit. Matched-stage
APIgap768MiB;externalfreechange80MiB. Old5120minimum missesby48MiB,3/3.
Physical/context/WSLcauseof thepairedgap remainsunresolved;not tensorcacheusage.

Source2f537bb,raw7e98c3f,parent16.474064291s<120. Three workers,45worker/102external
events,51tablerows. No model/tensorallocation/FLA/Triton/JIT/training/install/push.
435historicalprotectedfiles unchanged;NEXT_STEPS onlyversionedappend.
CPU120PASS/10legacytraining-CUDAexcluded beforefinallogginghardening;finished
targeted11PASS. Independentreview repairedpre-runinstrumentbugs andcorrected
initial unpaired848MiB narration to paired768MiB;rawanalysisalwayscorrect.

Project intent: Core +Training Factory +Intelligence System;quality,reliability
and realtask success percompute. Next technical proposal is separately scoped
smallkernelgate design,then realtext/data/evaluation—not automaticgate001retry.
A remainsbaseline,B candidate,C deferred;optimizedGDN stillNOTTESTED.

---

Previous status retained verbatim below.

# Foundation engineering gate001 — 2026-11-18

**ENGINEERING NO-GO at CUDA memory intake. A/B CPU implementations passed;
optimized GPU readiness and performance remain untested.**

- [Gate result and GPT-6 handoff](research/FOUNDATION_ENGINEERING_GATE_001.md).
- [A implementation](architectures/GENESIS_A_IMPLEMENTATION.md),
  [B implementation](architectures/GENESIS_B_IMPLEMENTATION.md).
- [Raw failures, analysis and replay](results/foundation_engineering_001/README.md).
- [Next decision](research/FOUNDATION_NEXT_STEPS.md).
- [Scoped Builder handoff](experiments/FOUNDATION-ENGINEERING-001/BUILDER_HANDOFF.md).

Canonical A-S69,744,640p/B-S68,693,584p implemented with explicit cache/state,
known GDN recurrence and two independent CPU mathematical forms. CPU110testsPASS,
10excluded (old training/CUDA),30.36s. Small-model full/token/chunk,causality,
padding,resets,persistence,gradients and count checks pass; no GPU math PASS.

Source/protocol511d570; parser failure run001retainedd12af8d; prospective repair
f93b7ce; CUDA intake failure raw/analysisf648e6e. Run002CUDAfree<5120MiB after
initialization; exact byte count was not saved before assertion. Initial NVIDIA
query5920MiB does not explain this discrepancy. Optimized FLA import,JIT,SDPA GPU
checks and all model measurements were not reached. No model OOM or kernel
incompatibility observed. Generic rawREFERENCE_ONLY is a pre-import failure label.

Parent wall total6.775760917s;0/20timingcells,0GPUcomparisons,0optimizersteps.
No training,old checkpoint/data edits,venv installs or push. All386protected
historical files unchanged. Vetted MIT fla-core0.6.0/einops0.8.2 wheels were only
reviewed/extracted. B stays candidate,A mandatory baseline,C-MoE deferred.

Next proposal is a separately bounded CUDA memory-observability diagnostic.
Do not automatically retry,lower thresholds,train,scale or restart MQAR.

---

Previous status retained verbatim below.

# Foundation architecture selection — 2026-11-17

**B is the target family, A-GQA is the required baseline/fallback, C-MoE is deferred.**
This is an engineering direction, not a demonstrated quality/performance winner.

- [Decision and GPT-6 handoff](research/FOUNDATION_DECISION.md).
- [Seven-model primary-source review](research/FOUNDATION_ARCHITECTURE_REVIEW.md),
  [55-row evidence matrix](research/FOUNDATION_EVIDENCE_MATRIX.csv).
- [A/B/C specifications, exact counts and cost assumptions](architectures/GENESIS_FOUNDATION_SPEC.md).
- [Retained analytical evidence](results/foundation_selection_001/README.md).

New branch research/foundation-architecture-selection from cleanb9ffc32;
source freezeeabd91c. Twelve designs verified by formula/meta-shapes; independent
replay numerical files identical. These are analytical estimates, not GPU model
benchmarks. Observed localRTX4050SM89/6141MiB supports only small-scale fit tests;
no7B full training feasibility. At~6.4B, A/B AdamW state alone~96GiB; C with
similar active budget~204GiB because all experts retain weights/optimizer states.

Seven papers, six pinned official configs/cards, eleven repositories and licenses
inspected. OLMo openness supports B as a reference; its MHA/DroPE and numerical
serving issues are retained. Qwen/K3 custom licenses, source/count conventions,
packed exports, MTP/vision/n-gram extras and unresolved details remain explicit.
No new MQAR, learning, vendor-weight/data downloads, existing checkpoint edits,
package installs or push. No claims about GENESIS frontier quality or novelty.

Quality:91 tests pass in38.05s; five historical training tests intentionally
excluded. Existing CUDA smoke tests run without optimizer updates. All358
protected files unchanged;17newlocal links verified. Independent read-only
review/replay records are retained with results. Next recommended work is bounded
kernel/streaming/serving qualification, not automatic training.

---

Previous status retained verbatim below.

# GENESIS LAB — фактический статус, 2026-11-17

## EXP-003-Q1 learning pilot — completed, effect inconclusive

[Q1_LEARNING_PILOT](research/Q1_LEARNING_PILOT.md) records the one-seed bounded
pilot. New branch research/exp-003-q1-learning-pilot from clean c85c194;
protocol/config/prospective data frozen8650fa1, raw evidencef1a57b1.
DESIGN VERIFIED; BASELINE QUALIFIED; PILOT COMPLETED900/900steps.
Total parent wall102.011s<600s; peak main+evaluation157.510MiB allocated,180MiB
reserved. No architecture/source change; original1,101,888p Transformer.

Qualification:train17152/17152, fresh ID1072/1072;128/128query-switch pairs and
128/128value-change pairs. Main fresh ID1440/1440each, but common-held macro:
A22.9261%,B32.03125%,A−B−9.1051pp. Conditional noise95%[−19.7191,+1.5089]pp;
model-seed interval NOT ESTIMABLE. Unseen value-CF6/96vs27/96. Neither beats the
support-complement predictor's expected50% primary accuracy.
TOPOLOGY EFFECT INCONCLUSIVE; NEXT EXPERIMENT NO-GO for scaling/automatic training.
No isolated lambda2 or robust token-ID/seed claim; no novelty claim.

[Standalone CPU audit](experiments/EXP-003/audit_learning.py) independently
reconstructs labels/metrics and replays checkpoints:5024queries per arm,
0argmax mismatches. Retained results/EXP-003/learning_audit_001/AUDIT.json PASS.
305preexisting hashes,including197EXP-001/002/prior-art files,unchanged.
86tests before freeze,87post-run;5historical optimizer tests outside scope excluded.
No errors/retries/additional seeds/GDN/Hybrid training or push. Final now consumed.
Next permitted work requires a new question/protocol; smallest recommendation is
an existing-checkpoint diagnosis of ID success versus held-binding failure.

---

Previous stage (historical):

## Q1: возможность контролируемого дизайна — GO

Ветка `research/exp-003-topology-design`, база clean`4b3e1da`.
[Q1_DESIGN_AUDIT](research/Q1_DESIGN_AUDIT.md): два связных неизоморфных
3-регулярных support-графа5+5/15рёбер, одинаковые степени/маргиналы/расстояния,
разные spectra и C4counts5/6. Нормализованные λ2=.460655337083/.333333333333.
Минимум5+5 относится к выбранному connected regular balanced классу; connected
nonregular balanced pair существует уже4+4, disconnected pair3+3.

[Инструмент](experiments/EXP-003/graph_design.py), [черновик протокола](experiments/EXP-003/PROTOCOL_DRAFT.md).
720sequences/cycle,32tokens,2queries; полные token-by-position/label margins
точно совпадают. Shared lookup2000, common-unseen656querycells,96fixed-query
counterfactualpairs,160seen+160unseen overwritecases.10whole-replicate relabelings;
197protected old hashes сохранены. Source frozen`d17930a`, CPU raw`661b815`.
Независимый CPU replay дал побайтно тот же design.json;
[финальная read-only проверка](experiments/EXP-003/FINAL_REVIEW.json) PASS.

CPU graph/data audit3.153123421s (specified computation interval, не GPUtraining).
78tests PASS,5legacy optimization tests deselected по запрету на обучение.
Новых optimizer runs,checkpoint edits или push не было. **GO_DESIGN_ONLY**:
данные позволяют будущий support-family contrast; нейросетевой эффект неизвестен.
Joint frequencies,cycles,twins меняются одновременно: λ2 causality не изолирована.
Следующий шаг — отдельная ограниченная baseline qualification/registration с
новым finaltest и исправлением timeout вне frozenEXP-002, без автоматического запуска.

## Prior-art gate перед EXP-003 (предыдущий этап)

Ветка `research/prior-art-novelty-audit` от чистого `068c33f`.
[Полный аудит](research/PRIOR_ART_AUDIT.md) проверяет семь первоисточников,
методы и доступность официального кода; [передача GPT-6](research/PRIOR_ART_GPT6.md).
MQAR, GDN+SWA, query-feedback и held-out variable–value bindings уже опубликованы.
Простое продолжение counterfactual/overwrite EXP-003 — `REPLICATION`, а не
новая архитектура. Ни одна гипотеза не получила `POTENTIALLY_NEW`.

Предложены три отдельные проверки: geometry of binding support; contraction
versus retention в query-feedback; certified skipping с учётом полной стоимости.
Приоритет — сначала выполнимость matched graph design, без обучения. Прежний
four-key support не позволяет требуемого topology contrast. На том этапе
протокола EXP-003 не было; теперь создан только draft. Новые архитектуры,
training runs и push не выполнялись.
Семь текстов проверены с оговорками доступа/версий: OpenReview403, PNAS publisher
SI не получен, использовано авторское приложение. Внешние результаты не
воспроизводились. Ниже сохранены факты завершённого EXP-002.

**EXP-002 завершён: существующий Transformer обучается извлечению по ключу на
ограниченном распределении. Обобщённое правило памяти пока не освоено.**

[Результат EXP-002](experiments/EXP-002/RESULT.md),
[диагностика](research/baseline_learning_diagnosis.md), [живое состояние](NOW.md).

## Реализовано и проверено

Ветка `research/exp-002-baseline-learning` создана от чистого `69e1f8e`.
Transformer EXP-001 не менялся: 1 101 888 параметров, два слоя, ширина 192,
четыре головы, FFN 608, RMSNorm, RoPE, causal SDPA, 275 выходов.
Добавлены отдельные данные и runner EXP-002, проверки запросов и разметки,
ограниченная калибровка обучения, фиксация весов до открытия final test,
независимый parser и воспроизведение checkpoint на CPU.

**67 тестов прошли за 41,75 с до заморозки исходников**, включая 24 новых теста
EXP-002 и CPU/CUDA smoke. Проверены положения query/target, loss mask и shift,
RoPE, causal attention, отсутствие доступа к будущему, streaming, overwrite,
разделение данных, запрет преждевременного final access и сохранение ошибок.
Ошибки shift/mask/RoPE как объяснение EXP-001 не обнаружены.

## Реальные результаты

| Проверка | Результат |
|---|---|
| Tiny: 16 фиксированных примеров | 16/16 на 20-м шаге; 8/8 исходных пар запросов |
| Tiny: перестановка значений / перезапись | 0/16 и 0/16: только запоминание |
| Калибровка | 9 настроек завершены; последняя прервана лимитом времени |
| Выбранная настройка | Curriculum: 2 → 4 ассоциации, LR 0.001, 1000 шагов |
| Fresh validation после обучения с нуля | 256/256 |
| Закрытый основной тест | 256/256; constant 57/256; random expectation 64/256 |
| Парная смена query key | 64/64: оба ответа правильны и предсказание меняется |
| Все условия final test вместе | 900/1280; общий критерий устойчивости не пройден |
| Действительно невиданные связки | **0/78**; остальные запросы этой группы 49/50 |
| Запросы к перезаписанному ключу | **17/64**; неизменённый ключ 64/64 |
| CPU replay | Все **1280/1280** ответов совпали с GPU |

Заранее заданные узкие критерии H1/H2 пройдены. Общий критерий по всем условиям —
нет. Разделение ошибок по перезаписанным ключам и невиданным связкам сделано
после scoring и обозначено как описательная диагностика: метрики, пороги и
выбор модели не менялись.

## Стоимость и ограничения

Один seed инициализации 42. Python 3.12.13, PyTorch 2.13.0+cu130, CUDA 13,
RTX 4050 Laptop с 6 438 780 928 байт VRAM, float32, TF32 выключен,
детерминированный режим, два CPU-потока.

Tiny phase: 2,122516 с. Fresh training: 1000 шагов, 512 000 токенов,
32 000 размеченных запросов; 34,393125 с всей фазы, из них 33,643081 с обучения
без validation. Пик выделенной памяти при обучении — 99,106 MiB, reserved —
112 MiB. Это счётчики PyTorch allocator, а не вся VRAM процесса.
Final evaluation: 0,988111 с; CPU-аудит с replay: 4,903481 с. Преимущество
по скорости или памяти над другими архитектурами не измерялось.

Калибровка остановлена внешним timeout 365 с с exit124. Последний arm `values`
имеет лишь журнал до 800-го шага; точные выполненные шаги, полный wall time и
итоговый score неизвестны. Выбор восстановлен тем же правилом из девяти COMPLETE
настроек, без продления или повторов. Это дефект корректного завершения
инструмента; см. [INCIDENT_001](experiments/EXP-002/INCIDENT_001.md).

Основная задача использует четыре ключа, четыре значения, длину 32 и 2/4
ассоциации с исключёнными training bindings. Это не квалификация прежнего режима
128 ключей / 128 значений. Контроли коррелированы; final seal процедурный,
не криптографический. Один seed не оценивает разброс. Причина прежнего EXP-001
не изолирована: несколько условий обучения изменились одновременно.

## Сохранность и воспроизводимость

Все 70 защищённых файлов EXP-001 сохранили SHA-256. Коммиты `b5a106be…` и
`f05cf817…`, их результаты и исходники не менялись. Старый отрицательный
[пилот EXP-001](experiments/EXP-001/RESULT.md), GL0 и аудит NotebookLM сохранены.
Известное удержание лишней памяти KV-кэшем не исправлялось в этом опыте.

EXP-002: исходники и анализ `5e2738b`, данные и seal `19c9206`, выбор `d979cc5`,
веса **до final scoring** `fc8f54a`, сырые финальные результаты `c612de0`.
[Manifest](results/EXP-002/raw_manifest.json),
[команды](results/EXP-002/run001/execution_record.json),
[CPU-аудит](results/EXP-002/run001/final_audit.json),
[независимая агентная проверка](results/EXP-002/run001/independent_final_review.json).
Отдельный read-only агент пересчитал метки, ошибки, exposure counts, хеши и
хронологию; это не внешний peer review. Push, гибридного обучения и новых seeds
не было. Ising Engine не изменялся.

## Дальше и передача GPT-6

Ответ на вопрос «может ли baseline учиться?» — да, в указанном узком режиме.
Следующий отдельный вопрос: можно ли изменением **обучающих данных** научить тот же
Transformer переносу связок и правилу latest-write-wins? Нужен новый протокол,
контрфактические training cases и новый закрытый тест; нынешний уже открыт.
Сначала исправить graceful timeout вне замороженного EXP-002. Гибриды и
дорогостоящие многосидовые серии автоматически не запускались.

Ключевые числа для GPT-6: 67 tests PASS; tiny 16/16 на 20 шагах; fresh training
34,393125 с; primary 256/256, query pairs 64/64; **unseen bindings 0/78,
overwritten key 17/64**; CPU replay 1280/1280 PASS. Узкая квалификация пройдена,
общее правило не квалифицировано. [12-section handoff](experiments/EXP-002/BUILDER_HANDOFF.md).


## 2026-11-22 — A002 actual GPU campaign: PARTIAL

Environment recovered: canonical write+fsyncPASS, RTX4050SM89 CUDAavailableTrue.
A001 dirty work preserved as291f079/3bf5c7a. SourceR0014a9ed65, independent
PASS_PRE_RUNf29de69 (20CPUtests independentlyPASS), raw7561f70. Exactly1campaign,
outer280.96s, parent280.512410104s; stopped at workdeadline during backward JIT.
FP32recurrent/chunk full matrices16eachPASS;192comparisonsPASS. Independent
CPUrecompute250GPUwitnesses/2oraclesPASS;maxabs rec5.113856261e-7,
chunk5.686300262e-4 within frozen mixed tolerance. GRADIENTS/BF16/steady timing
NOT_TESTED; memoryqualificationNOT_TESTED withoutfinal/lifetime observation.
Maxsavedpeakallocated268548608/reserved270532608bytes,minfree4510973952.
Source/protected/rawhashes intact; A001 remainsPARTIAL. A002claimconsumed,
no retry/training/optimizer/Gate004/push. See new A002report andnextsteps.
