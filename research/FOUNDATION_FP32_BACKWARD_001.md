# FOUNDATION FP32 BACKWARD001 — PARTIAL до GPU worker

2026-11-22. **Одна разрешённая попытка выполнена; GPU worker не создан.**
Первое достоверное препятствие — обязательный внешний NVIDIA-запрос: supervisor
не наблюдал успешное завершение в2.9s рабочего окна внутри3s allowance
(100ms оставлены для cleanup). Это не установленная ошибка GDN, JIT, SM89 или OOM.
**FP32 backward и градиенты остаются NOT_TESTED.**

## Подготовка и сохранность

Ветка `research/foundation-fp32-backward-001`, базаbfb6280.
Прочитаны AGENTS, A002report, missing001/nextsteps и strategic direction.
Исходный Git чистый; запись+fsync в каноническом репозитории проверена.
Preflight: `/dev/dxg`, torch.cuda.is_available=True, RTX4050LaptopSM89,
UUID462b4d1e-8acd-8721-7759-470ae5e4bc33, driver591.62,
Torch2.13.0+cu130,Triton3.7.1,FLA0.6.0,NumPy2.5.4.
Отдельный environment-preflight процесс инициализировал CUDA только для определения
устройства/памяти:5318377472free/6438780928totalB,allocated/reserved0/0.
Это preflight, не измерение памяти backward-кампании и не kernelexecution.

1088старых trackedfiles сохранены; только live NOW/STATUS/research_log обновлены.
A002claim/raw/checkpoints, missing001 и originalTritoncache неизменны.
Новый отдельный claim создан ровно один раз; его не сбрасывали и не повторяли запуск.

[Протокол](../experiments/FOUNDATION-FP32-BACKWARD-001/PROTOCOL.md),
[config](../experiments/FOUNDATION-FP32-BACKWARD-001/CONFIG.json).
Матрица B1/T64/H2/K=V32/nonzeroh0, FP32, два прежних betaрежима;6gradients.
Формулы, objective(mean(o²)+mean(state²)), officialgeneric flags и допуски A002
не менялись. Градиенты:pointwise atol2e-6,rtol.02 AND relativeL2≤.02.
Два CPU-эталона согласованы доGPU; повторяемость планировалась2backwards/case.

## Кэш, память и independent pre-run review

Сверены462filehashes/56completeSM89groups; copied456eligiblefiles в новый
`triton_fp32_backward001_run001`, переведены392absolutechildpaths на приватный
каталог. Исходный `.so` и5незавершённых IR/PTX/source исключены. Complete CUBIN,
source/dtype provenance, versions и metadata сверены. Во время этой попытки
приватный кэш не использован: все456файлов/иххеши остались как вCACHE_SEED.
Runtime cachehit/miss и compilation time **NOT_TESTED**, а не измеренные нули.

405FLA/31einops RECORD/extractedbyte checks, pinnedwheelSHA PASS. Staticmemory
bound403850240B=385.1416015625MiB включает256MiBautotunerL2flush+128MiBreserve+
live/workspace/adjoints. Это оценка; runtime caps512MiBadditional/1024MiBfree/300s.
FP32-only сценарий13–14новых compilecandidates≈134.6s был признан реалистичным,
без гарантии завершения. Ресурсного расширения не было.

Новый supervisor держит ownleaderWNOWAIT до bounded-наблюдения завершения
non-Z/X членов его группы, затем atomicreap/ownershipretirement. Не сигналит
произвольные найденные PID; unrelated session сохраняется. Старые frozen tests
и A002supervisor не менялись. Новые13CPUtests PASS1.47s и2.11s; независимые
13PASS2.49s. Проверены timeout/noRetry, stdout/stderr+traceback, firsterror,
leaderexitbeforegrandchild, delayedsettlement, absolutedeadline и cacherelocation.
Torch CPU-preflight отделён от launcher; parent перед fork не импортирует Torch.

Frozen sourcebacb5cd; независимый source-bound PASS_PRE_RUN закоммичен0228dd8.
Reviewer `/root/fp32_backward_review` проверил74source+source-map hash,
1088historical/462originalcache/456private hashes. Review — read-only агент,
не внешний человек; GPU-корректность этим не установлена.

## Что произошло в единственной попытке

Execution source0228dd8; cleanGit до claim. ClaimUTC2026-11-22T11:45:14Z.
Rawfreeze47b7ab4, [17-file manifest](../results/foundation_fp32_backward_001/RAW_SHA256.json).

| Наблюдение | Значение |
|---|---:|
| Outer launcher wall, GNUtime |8.44s|
| WATCHDOG snapshot elapsed |7.083205777s|
| Final SUMMARY elapsed |7.110147294s|
| Parent exit |2|
| Worker creations |0|
| GDN/SDPA kernels, backward, witnesses |0|
| First owned-query group settled |2.944518589s от старта supervisor|
| First group cleanup duration |0.018704739s|
| Remaining owned / cleanup errors |[] / []|
| Hard deadline marker |пуст|

Первый before_device запрос произвёл100bytes корректного stdout с GPUUUID,
driver591.62,free5920MiB; stderr пуст. Но успешное завершение процесса до deadline
родитель не зарегистрировал: TimeoutError возник в polling sleep. Нельзя
утверждать «NVIDIA не вернула данные» или приписывать весь интервал исполнению
NVIDIA: raw не отделяет время драйвера/завершения процесса от задержки наблюдения
родителем. Первопричина задержки не установлена. Установлен именно отказ
completion/observation contract выбранного harness.

Собственный запрос остановлен и group settlement подтверждён до3s allowance.
Плановые after_device/after_thermal наблюдения затем завершились с exit0,
примерно за2.1/2.0s полного наблюдения. GPU снова опознана;58°C,SM1755MHz,
mem7000MHz,11.38W — это отдельный idle/cleanup snapshot, не энергия/режим
исполнения GDN. Worker не запускался, FLA/Triton в GPUworker не импортированы.
Никакого автоматического retry или «использования оставшихся секунд».

## Фактические статусы

| Поле | Результат |
|---|---|
| FP32_FORWARD |INHERITED_VALIDATED_A002|
| FP32_BACKWARD |NOT_TESTED|
| GRADIENTS |NOT_TESTED|
| MEMORY |PARTIAL — нет campaign CUDAintake/final/lifetime peak|
| STEADY_TIMING |NOT_TESTED|
| BF16 |NOT_TESTED|
| OVERALL_PRIMITIVE_GATE |PARTIAL|

Нет новых numericalerror/toleranceratio, GPUexecution latency, peakallocated/
reserved, finalCUDAfree или compilation timings. Не подставлять preflightmemory
вместо отсутствующих campaign данных. CPU-аудит raw PASS означает целостность и
корректную интерпретацию PARTIAL с0workers, а не backwardPASS: численных GPU
сравнений0. Независимый reviewer подтвердил те же факты и сохранность всех хешей.

## Вывод и GPT-6 handoff

Мы снова остановились на выбранном нами обязательном external-observation gate,
хотя GPU доступна и первый запрос успел вывести корректные данные. Поэтому сейчас
следует исправлять prospective orchestration, а не предполагать ошибку GDN или
наращивать JIT/memory budget. [Следующее предложение](FOUNDATION_FP32_NEXT_STEPS.md):
первым выполнить ownedworker CUDAintake, внешнюю SMIтелеметрию отделить от
блокирующего условия запуска; заранее определить обработку её ошибок. Новый
контракт, тесты и независимый review обязательны; никакой код старого запуска
задним числом не исправлялся. Новая попытка требует отдельной авторизации.

FP32backward не подтверждён, поэтому BF16Gate пока не подготовлен как исполняемый
эксперимент. Полные A/B, Gate004, обучение и cloudjobs не запускать. A обязательный
baseline, B кандидат, преимуществ B по качеству/скорости пока не установлено.
