# GENESIS LAB — Журнал исследований (Research Log)

Хронологический реестр исследовательских циклов, аудитов и инфраструктурных решений проекта `GENESIS LAB`.

---

## Запись 001 — Техническая квалификация базового стенда `GL0`
- **Дата:** `2026-11-16`
- **Коммиты:** `828b3d3` (заморозка моделей и протокола), `fbe6429` (воспроизведение предсказаний из чекпоинтов), `f30f002` (артефакты прогона), `ed89fac` (фиксация отчёта).
- **Описание:** Создан базовый пакет `genesis_lab` (`data.py`, `models.py`, `run.py`, `analyze.py`) для четырёх референсных семейств (`transformer`, `gru`, `selective_ssm`, `hgm` = Local Attention + GRU + Сигмоидный гейт).
- **Результаты:** Все 18 модульных тестов пройдены; выполнены 12/12 запусков на GPU NVIDIA RTX 4050 Laptop (37.9 с); 480/480 предсказаний воспроизведены из чекпоинтов.
- **Вывод:** Инженерный инструмент квалифицирован (`PASS`). Превосходство архитектур памяти не установлено (точность 0–8.33% на микро-бюджете из 32 шагов при уровне случайного угадывания 3.125%).

---

## Запись 002 — Hypodive Falsification-First аудит черновика `SG-GDN` (`antigravity_audit_001`)
- **Дата:** `2026-11-16`
- **Артефакты:** [`research/HYPODIVE_TRIAGE.md`](HYPODIVE_TRIAGE.md), [`tools/audit_antigravity.py`](../tools/audit_antigravity.py), [`results/antigravity_audit_001/findings.json`](../results/antigravity_audit_001/findings.json).
- **Описание:** Проведён беззатратный (CPU-only, 0 шагов обучения) фальсификационный аудит черновика `SG-GDN` из внешней папки `/home/eldos/ising_engine/GENESIS_LAB_RESEARCH/`.
- **Обнаруженные и воспроизведённые контрпримеры:**
  1. Отсутствие полных классов моделей и генераторов в `experiment_001.md`.
  2. Сброс ровно 0 нейронов в `apply_continual_plasticity_step` при `192 * 1e-3`, неизменность входящих весов из-за advanced indexing в PyTorch и скачок выхода на `15.7122` при принудительном обнулении исходящих весов.
  3. Пропуск матрицы момента и вектора ошибки в расчёте памяти состояния (реальное отношение `16.00×`, а не `21.33×`).
  4. Алгебраическое расхождение с каноническим Gated DeltaNet (`0.0` вместо `0.25` при $S=k=1, v=0, \alpha=\beta=0.5$ из-за отсутствия множителя $\alpha_t$ перед вычитаемой проекцией $(S_{t-1}k_t)k_t^\top$).
  5. Невязка предсказания («удивление») выше на случайном непредсказуемом шуме, чем на предсказуемом важном ключе.
- **Вывод:** Прямой запуск первоначального черновика `SG-GDN` закрыт (`NO-GO`). При переходе к `EXP-001` используется строго каноническое уравнение Gated DeltaNet без смешения с неисправленными контроллерами.

---

## Запись 003 — Развёртывание `RESEARCH INFRASTRUCTURE 001` и верификация первоисточников
- **Дата:** `2026-11-16`
- **Задания:** `001`–`007` (Единый исследовательский репозиторий, статус NotebookLM, контейнер `RPT-001`, научная верификация 9 утверждений и 12 архитектур, матрица `literature_matrix.csv`, протокол и минимальные тесты `EXP-001`, инженерные правила `AGENTS.md`).
- **Ключевые результаты верификации литературы ([`research/sources/VERIFICATION_REGISTRY.md`](sources/VERIFICATION_REGISTRY.md)):**
  - Подтверждена теорема **Impossibility Triangle** (`arXiv:2605.05066`, Yan Zhou, 2026) и коммуникационная нижняя граница $\Omega(L \log |\Sigma|)$ (`arXiv:2402.01032`, `arXiv:2312.04927`).
  - Разграничены **Gated DeltaNet-1** (`arXiv:2412.06464`, ICLR 2025) и **Gated DeltaNet-2** (`arXiv:2605.22791`, Май 2026, разделение поканальных гейтов стирания $b_t$ и записи $w_t$).
  - Подтверждены методы стабилизации **Gated KalmaNet** (`arXiv:2511.21016`, Ноябрь 2025): адаптивная регуляризация числа обусловленности и блочно-параллельная итерация Чебышёва.
  - Выявлено важное уточнение по **ParaTTT** (`arXiv:2610.38255`, Октябрь 2026): заявленное ускорение **32×** относится только к внутреннему циклу траектории на контексте 4K (2 шага уточнения), тогда как сквозное ускорение обучения модели 340M составляет **4.9×**.
  - Разделены первоисточники **MatMul-Free LM**: результаты для GPU и FPGA (13 Вт на Stratix 10) опубликованы в `arXiv:2406.02528` (2024), а перенос на нейроморфный процессор **Intel Loihi 2** — в отдельной работе `arXiv:2503.18002` (Март 2025).
- **Статус `EXP-001`:** Технический план, оценки ресурсов, модульная реализация канонического `GatedDeltaNet` и гибрида `Transformer + GatedDeltaNet` и минимальные тесты инвариантов подготовлены в `experiments/EXP-001/` и `src/`. Полное обучение не запускалось и ожидает утверждения пользователя и GPT-6.

---

## Запись 004 — TASK 002: коррекция исследования, 2026-11-16

Запись 003 сохранена как история; её теорема Impossibility Triangle ошибочно
помечена подтверждённой: статья 2605.05066 отозвана автором из-за ошибки
доказательства. [audit_001.md](audit_001.md) содержит первоисточник и другие
уточнения: версии MatMul-free, projected FPGA throughput, scope ParaTTT,
упрощённый GDN reference и фактическую single-query задачу.

Сохранены десять оригиналов агента с manifest. Три полных сырых отчёта отсутствуют;
GENESIS Core-1 не проверен. Старый SG-GDN-аудит и GL0 не изменялись. Явный
verify_exp001_minimal дал 27 passing tests; новый CPU-аудитор проверил 1024
diagnostic examples, независимое матричное тождество и loss-connected параметры.
Полного обучения и GPU-замеров не было.

Подготовлен перспективный AMENDMENT-001 с отдельной overwrite-метрикой,
согласованными controls и exploratory статусом. Для исполнения ещё нужен runner,
его независимая ревизия и source/config freeze. Оценки секунд и VRAM не измерены.

## Запись 005 — четырёхмодельный MQAR, bounded seed42 pilot, 2026-11-16

Новый явный запрос владельца: реальный MQAR, Transformer/DeltaNet/GDN/Hybrid
по1.10M, причинность/chunk/cache, короткий GPU pilot. Точный полный составной
текст NotebookLM сохранён в RPT-002; это один текст, не три разных отчёта.
Научный аудит дополнен разделом7. Старые записи выше описывают прежние стадии.

Snapshot119c093; source/config/analysis freezeb5a106b; raw resultsf05cf81.
43 теста PASS, калибровка24.700s, все4 pilot COMPLETE580.570s. По100 шагов,
51,200 train tokens, одинаковые76 test sequences/304 query answers.
Correct: Transformer3, Delta1, GDN4, Hybrid0; все0/38 overwritten-key correct.
Никакого архитектурного преимущества или полезного recall learning не показано.
CPU checkpoint replay1216/1216 PASS за72.576s; отдельный stdlib agent-review
подтвердил labels/hashes/counts/budget. Не внешний peer review.

Обнаружено лишнее удержание QKV storage через V view у полного attention:
12MiB prefill cache при2048 вместо компактных K+V6MiB. Замер сохранён;
коэффициент memory superiority не заявляется. Frozen source не переписывался.
Документальная неточность сохранности прежнего audit исправлена отдельной
CORRECTION_001. Полной серии/новых seeds/push не было.

[RESULT](../experiments/EXP-001/RESULT.md) содержит стоимость/strata/lesions,
ограничения и оценки будущих запусков. Следующий вопрос: квалификация обучения
Transformer на свежем простом key-dependent recall, прежде чем усложнять модель.


## Запись006 — EXP-002 baseline learning,2026-11-17

От clean69e1f8e,branchresearch/exp-002-baseline-learning;model неизменён.
67tests PASS41.75s,sourcefreeze5e2738b,data/seal19c9206.
Tiny16/16@20steps2.122516s,ноvalue permutation/overwrite0/16.
Calibration9 COMPLETE,values censored внешним365s timeout/exit124;
selection recovered same frozen rule,не новыйпоиск,см.INCIDENT_001.
Curriculum,A2→A4,LR.001,1000steps:selectedvalidation256/256.

Fresh initialization42/new24001data:1000steps,phase34.393125s,trainpeak99.106MiB.
Weightsfc8f54a committed перед scoring. Final primary256/256,querypairs64/64;
all900/1280. Posthoc critical partitions:held-out queried bindings0/78,
overwrittenkeys17/64. Узкаяlearning qualification PASS;allstrata FAIL.
Frozen audit +CPU1280/1280 replay PASS4.903481s;independent agent rawparser
подтвердил hashes/counts/chronology,не внешний peerreview.70 EXP-001protected unchanged.
Rawresultsc612de0;[RESULT](../experiments/EXP-002/RESULT.md).

Finaltest consumed. Не установлена единственная причина EXP-001,не доказаны
новаяархитектура/общееrecall/robustoverwrite. Следующийвопрос — влияние
контрфактическихtrainingcases накомпозиционныйперенос,сновымтестом ипротоколом.
Новыхseeds,hybrid/fulltraining,push или IsingEnginechangesнебыло.

## Запись007 — prior-art/novelty gate, 2026-11-17

От clean068c33f создана research/prior-art-novelty-audit. Семь primary works
прочитаны по основным текстам/методам с явными ограничениями доступа и версий;
пять официальных code trees зафиксированы SHA, но не запускались. Дополнительно
проверены ближайшие coverage/curriculum/stability/delta-skipping аналоги.
[PRIOR_ART_AUDIT](PRIOR_ART_AUDIT.md) содержит Novelty Matrix и три вопроса.

Broad GENESIS claims — KNOWN/REPLICATION; same-layer fusion INCREMENTAL;
Core-1 и практическая certified skip экономия UNVERIFIED. POTENTIALLY_NEW не
присвоен. Wu2025AppG уже исключает variable-number пары; GDN-H1/H2 уже SWAhybrids.
Приоритетный следующий вопрос — degree-matched binding-support geometry,
сначала проверка дизайна без training. При K=V=4, degree3 contrast невозможен
с точностью до relabeling. Это не новый EXP-003 protocol.

EXP-001/002 источники/результаты/checkpoints не изменены; новое обучение и push
не выполнялись. Результаты чужих публикаций не воспроизведены. Подробная
версионность, код, hashes и ограничения — research/literature registry;
короткая передача — [PRIOR_ART_GPT6](PRIOR_ART_GPT6.md).

## Запись008 — Q1 graph/data feasibility, 2026-11-17

От clean4b3e1da создана research/exp-003-topology-design. Source/черновик
зафиксированыd17930a до CPUrun; retained evidence661b815. Два connected3regular
5+5/E15 supportgraphs,VF2noniso,λ2=.460655337/.333333333,C4=5/6,distances equal.
No connected3+3 pair found after all512matrices; connected nonregular4+4 witness
retained. Minimal5+5 is conditional on regular balanced connected chosen scope.

Generator720/cycle,T32,2queries; exact key/value/position/label balance96writes/edge.
Shared2000lookup,656common-heldcells,96same-query one-value-token CFpairs,
160seen+160unseen overwritecases. Independent token oracle10,784base labels,
10fixed-whole-replicate relabelings;197old EXP/prior-art hashes unchanged.
78testsPASS37.85s,5legacy optimizing cases excluded per explicit no-training
instruction; no old tests edited. Independent agent checked16,544labels on an
expanded fixture and separately countedcycles. CPUcompute3.153123421s, not speedclaim.

[Q1_DESIGN_AUDIT](Q1_DESIGN_AUDIT.md): GO_DESIGN_ONLY. Joint support/conditional
frequencies,cycles,twins co-vary; no isolated λ2 causality or neural benefit shown.
Added nearest bipartite concept-percolation prior art, without changing oldaudit.
Next is separate baseline qualification + frozen learning protocol/newsealedtest;
none started. Checkpoints,EXP-001/002 and IsingEngine untouched; no push.
Final independent CPU replay3.008152548s instrument/3.571195804s process,
design.json byte-identical SHA9bb863bd…; FINAL_REVIEW PASS, no blocking findings.


## Запись009 — Q1 learning qualification/pilot, 2026-11-17

От clean c85c194 создана research/exp-003-q1-learning-pilot. Design replay
byte-identical; protocol/config/prospective data frozen8650fa1 before GPU.
Rawf1a57b1. Resource estimate240.0856s passed; actual session102.0112s<600s.
Baseline536steps on13commonseen edges:17152/17152train,1072/1072freshID,
128/128querypairs and128/128valuepairs. Qualification checkpoint discarded.
Main fresh42 initialization shared,900/900pairedsteps,20completecycles/arm.
Fresh ID1440/1440each. Common-held macroA.22926136,B.32031250,gap−.09105114;
conditional95%[-.19719139,.01508912],one trainedpair => robustINCONCLUSIVE.
CFboth6/96vs27/96; NEXTNO-GO for scaling/automatic extra training.

[Q1_LEARNING_PILOT](Q1_LEARNING_PILOT.md) retains negative/inconclusive result.
No endpoint or parameter changes after final opening. Old reports/data/checkpoints,
modelsource and305prior hashes unchanged; no push.87postrun tests passed,
5legacy optimizer cases outside task excluded. Independent CPU checkpoint replay
5024queries per arm,0argmaxmismatches. Standalone CPU auditor/artifacts retained.
Next recommendation is a separately scoped fixed-checkpoint diagnosis, not a
rescue training run or architectural expansion.


## 2026-11-17 — foundation architecture selection (no training)

User strategy changed from novelty-first/MQAR to selecting a defensible foundation.
Read seven specified primary works, pinned six cards/configs and eleven official
repos; retained55 evidence rows and source/license hashes. Calculator eabd91c
checks12A/B/C shape sets and explicit FLOPs/memory scenarios; CPU/meta only,
0.127431096s interval. Independent replay identical. B target, A-GQA baseline/
fallback, C deferred; no quality/speed winner. OLMo stable-serving regression,
Kimi speed-claim inconsistencies, custom licenses and unresolved checkpoint
conventions retained.91tests pass,5optimizer tests excluded;358prior hashes
unchanged. No new MQAR, learning, weight/data downloads, checkpoint edits orpush.
See FOUNDATION_DECISION.md and results/foundation_selection_001. Next proposed
engineering gate needs bounded protocol; no automatic training from this record.


## 2026-11-18 — FOUNDATION ENGINEERING GATE001

Built canonical scale-S A/B, two CPU GDN mathematical forms and explicit state.
Counts69,744,640/68,693,584;CPU110PASS/10outside-scopeexcluded30.36s.
Originalfreeze511d570;run001pre-importparserfailure retainedd12af8d. Prospective
parser-onlyamendmentf93b7ce loweredbudget599s;run002memoryintakefailure retained
f648e6e. CUDAfree<5120MiB before FLA/model execution;exactbytes notpersisted.
Initialsmi5920MiB is not an explanation. Parenttotal6.775760917s;noGPUmodel
checks/timings or optimizersteps. NO-GO for engineering readiness, not B rejection.
No training/push;386historicalhashes unchanged. See FOUNDATION_ENGINEERING_GATE_001
and FOUNDATION_NEXT_STEPS: new bounded memory-observability proposal, no automatic
retry or threshold relaxation.


## 2026-11-19 — FOUNDATION CUDA DIAGNOSTIC002 and strategic direction

Prospective2f537bb -> raw7e98c3f. Threefreshworkers16.474064291s. ExactCUDAfree
5072MiB,total6140.5MiB;allocator0/0,nativeDriver/Runtimeagree. All3failunchanged
5120minimumby48MiB. Externalfree5920beforequery/5840after/5920afterexit;pairedgap
768MiB,not initialunpaired848MiBnarration. Rawanalysiscorrect;interpretation
correctionretained.80MiBexternalstagechangeobserved;exactunderlyingcauseunresolved.
NoGPUtensors/modelkernels/FLA/Triton/JIT/training/install/push.435oldhashesremain.
NEXT_STEPSversion002appendpreservespriorbytes. Next GO_DESIGN_ONLYforsmallnew
kernelgatewithnewworkloadjustifiedbudget;oldgate001andthresholdunchanged.
Owner's suppliedstrategicreport retained asdirection—not automaticallyverified
claims—in GENESIS_STRATEGIC_DIRECTION_001.md. Core,TrainingFactory,Intelligence
System;A/Bqualitypercompute,realtext,tools andevaluation afternecessarygates.


## FOUNDATION-KERNEL-003 — 2026-11-19: static memory contract blocked

Source765b8e7; officialFLA0.6.0 pinnedwheel/extractedbytes/5Gitfiles verified.
Cold genericTriton3.7.1 autotuner requires256MiB L2flush tensor plus live inputs;
proposed256MiB additionalallocatedcontract impossible. Independentagentconfirmed.
Initial132.5195MiBestimate omittedflush;retained,revised388.5195MiB includes128MiB
allowance.512MiB proposal only;1GiBfree/300s unchanged. GPU kernels/JIT/FLA import
NOTTESTED; noGPUcampaign/push.32CPUcases24gradients471protectedhashes pass.
CPU130PASS10excluded64.19s. Incidentretained:firstfilteromittedoldmicrotest,ran
2CPUAdamWsteps0.142310526s;interrupted105PASS19excluded61.26s,thenfixedfilter.
LegacyavailabilitydecoratorsqueriedCUDA;nogpukernels. Frozenoldresultsintact.
See FOUNDATION_KERNEL_GATE_003.md / FOUNDATION_KERNEL_NEXT_STEPS.md.


## FOUNDATION-KERNEL-003 A001 — 2026-11-19: PARTIAL at external observation

Owneraccepted512MiB/1GiBfree/300s,onecampaign,nooptimizer/retries. Prospective
source/config/reviewd0fabef,44CPUtestsPASS7.40s,independent17PASS2.52s.
CPUfullworkermockcaughtwitness_pathlogcollisionbeforeGPU;fixedandreviewed.
MandatoryfirstSMIqueryhit1stimeout(actualcall1.609547184s),parent2.165812110s;
workerneverspawned. PlannedcleanupqueriesreturnedRTX4050 driver591.62/free5920MiB/
51C. ThoseNVIDIAvaluesdonotreplaceCUDAbytes;allGPUoperator/memory/timingsNOT_TESTED.
Oneclaimretained;noautomaticretry,nofurtherGPUprobes/nooptimizer/training/push.
524oldhashesintact;independent49source+10reviewhashes andchronologyPASS.
See FOUNDATION_KERNEL_GATE_003_A001.md andnextA002proposal3squerieswithsame
resourcecontract,CPUparentmocks,freshreviewandnewexplicitcampaignauthorization.


## 2026-11-22 — FOUNDATION KERNEL003 A002, first canonical GDN GPU evidence

Oneauthorizedcampaign after environment recovery/source-bound independentreview.
BothFP32forwardmatrices16eachPASS onRTX4050SM89; independentCPUscan/triangular
audit250witnessesPASS. OverallPARTIAL: workdeadline interrupted backward JIT.
Completed compiler wall243.619s, outerlaunch280.96s. No gradients/BF16/steady
timing/finalmemory qualification. Preserve consumedclaim/raw7561f70 andA001.
No advantage claim or modelGate004; missing-stage proposal needs new authorization.


## 2026-11-22 — FOUNDATION-KERNEL-MISSING-001: GO_DESIGN_ONLY

Read-only A002cache/dependency/preservation review completed.56completeSM89groups,
462filehashes; unfinisheddqkwg excluded, noBF16binaries. FullT64minimalclosure
≈73newcompilecandidates; historical-mean scenario337.575s, independent resource
review rejected realistic fit300s. NoGPUcampaign/claim/cachewrite or budgetraise.
CPUpreflight4cases/twooracles/sixgradientspass; firstCPUtests28pass1failure retained
(immediatedescendantstateR), addedboundedobserver, next30pass3.54s, independent
30pass3.31s. No frozenA002test/supervisor edits. FullprimitivePARTIAL/Gate004NO-GO.
Proposalonly: newFP32-onlygradient+memory+timing protocol, separateapproval/review.


## 2026-11-22 — FOUNDATION-FP32-BACKWARD-001: PARTIAL before GPU

Sourcebacb5cd/review0228dd8, oneclaimUTC11:45:14Z/raw47b7ab4. Initialmandatory
NVIDIAcompletion/observationnotregisteredbefore2.9swindow(3sincludingcleanup).
100bytesvalidGPUstdout exists; rawcannotresolveexecutionvsparentobservationdelay.
0workers/0kernels;outer8.44s,parent7.110147294s,owned[]/cleanupErrors[],noretry.
13CPUtestsPASS2.11s, independent13PASS2.49s;1088protected/462oldcache/456private/
75source/17rawhashesPASS. Backward/gradients/timing/BF16NOT_TESTED,MEMORYPARTIAL.
Nextproposal: CUDAintakeworkerfirst, externaltelemetryseparate; newprospective
review/explicitauthorization required. Oldsources/resultsintact; noBF16/Gate004/
models/training/optimizer/cloud/push. OldA002forwardpositiveevidenceunchanged.


## 2026-11-22 — FOUNDATION-FP32-BACKWARD-002

CUDA-first parent/intake correction executed once: source132a8bb3/reviewd34b3e3/
rawa5ed971. IntakePASS and5verifiedCUBINhits. First blocker our inherited logger
TypeError duplicatepath duringforwardwitnesssave, beforebackward.0gradients,
0timings; overallPARTIAL, MEMORYPARTIAL (reachedforwardpathwithinbudget only).
Outer20.02s, allocated173568B/reserved2097152B, finalfree5104467968B; no retry.
Independentreview confirmed20raw/85source/1131historical/462cache preservation
and admitted missing actualworkerlogging integration. Unjournaledforward passed
separateCPUforensics, notbackfilled. Prospective uninstalled logger passes8CPUtests
includingactualworkerCPUmock; noGPUproof. Full-suite negatives retained separately.
Nextversion requires integratedCPUchecks, source-boundreview and separateapproval.
No BF16/Gate004/modeltraining/optimizer/cloud/push.
FinalCPUvalidation: original208PASS/5SKIP/2FAIL40warnings113.68s retained;
isolatedoldA00220PASS2.84s, remaining198PASS/5SKIP25warnings50.77s.
Splitprocess218PASS/5SKIP coversalltests; secondhistoricalalarmfailurecauseunresolved.


## 2026-11-23 — FOUNDATION-FP32-BACKWARD-003

Source8e547fa/reviewaf08adc/raw68d6750, onecampaign281.18s. Logger003integrated;
actualCPUentrypoint2regimes2repeats6gradnames2oracles9witnesses4timingcellsPASS,
notGPUevidence. Actualoldalarmmultithreadrace reproduced; newnative1threadguard
andownedcleanup testsPASS. CPU231PASS5SKIP/4optimizer-testsdeselected; independent
11supervisor+6workerPASS.194source/1186history/462oldcache/456private001/457private002
and19rawhashes unchanged. GPUCUDAintake+oneforwardwitnessPASS, firstbackward JIT
workdeadline~280s, noGPUgradients/steadytime/finalmemory.21compilerreturns10hits/
11cold summed254.939714875s;4WYvariants58.4/63.4/64.4/24.7s show JITestimateoptimistic.
Owned[]/cleanupErrors[],0.241270575scleanup; no retry. PrimitivePARTIAL/BF16NOT_TESTED.
New003cache67completegroups/11new, inventoryonlynotreuseapproval. NextCPU-onlyaudit
ofremainingcompilations before separatelyauthorizedreviewednewcampaign; noBF16/
A/Bmodels/Gate004/training/optimizer/cloud/push. Allnegativeevidence preserved.


## 2026-11-23 — FOUNDATION-FP32-JIT-CACHE-AUDIT-004

CPU-only independent saved-artifact audit, GO_DESIGN_ONLY; no GPU/ML import/JIT,
no cache writes/copy or campaign claim. Base5e3f11a.67complete/11new groups,469child
paths,549cachefiles and all historical manifests verified.21exact003returns;46
inheritedgroups have archived provenance without exact A002per-hashreturnlogs.
2WY+4reversecumsum candidates expected; unknown futurekey uppercount. Measured
21returns254.939714875s;300s completion NOT_JUSTIFIED. Conditional scenarios
85.749/208.761/569.597s;600s proposed NOTauthorized, original memorylimits unchanged.
SixstdlibtestsPASS and independent source/resultsreviewPASS; no backward numerical
PASS/finalmemory/steadytime. PrimitivePARTIAL/BF16NOT_TESTED; A/Bmodels/Gate004/
training/optimizer/cloud/push remain out of scope. See new audit004/nextsteps004.


## 2026-11-24 — FOUNDATION-FP32-BACKWARD-005 PREPARATION

CPU-only PASS_PRE_RUN, independentlysourcebound5b86069/map325. Newprivate545files
67completegroups9autotunes;469absolutechildrefs relocated in67indicesonly,478other
files byteidentical003;1356history/549sourcecache unchanged. SameoriginalFP32
B1T64H2K32V32/twobeta/tworepeat/sixgrad/twooracle/objective/tols. Prospective
600whole570work590cleanup560cooperative/512MiBallocated/1024MiBfree frozen.
Pre-freezereviewfound parentfinalization/Gitstartup self-dirty issues; fixed005only
andnegativeCPUtested, noGPUwasted.197unique tests/ PASS4optimizerDESELECT1legacy
forkwarning; finalsuper36/worker10,independent36/10PASS. CPUfull0039witness76comp
48norm4timingcellsowned[]; mockscannotqualifyGPU. ManifestSHA
1d86253a336d2230ce85f94b1335100ea85a512c1e80ec5c878335d31c209320 awaitingseparate
ownerapproval. No005GPUclaim/run001/realapprovalfile, noBF16/optimizer/training/
Gate004/cloud/push. PrimitivePARTIAL. See new005preparation report/nextsteps.


## 2026-11-24 — authorized FP32 BACKWARD005/run001 result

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


## 2026-11-25 — BF16001 CPU-only preparation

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


## 2026-11-26 — authorized BF16001/run001 GPU result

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


## 2026-11-26 — FOUNDATION MODEL GATE004 CPU design, execution blocked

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
