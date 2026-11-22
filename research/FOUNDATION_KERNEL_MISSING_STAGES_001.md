# Missing-stages qualification001 — GO_DESIGN_ONLY, без GPU

2026-11-22. Ветка `research/foundation-kernel-missing-stages-001`, база147f91f.
**Подготовка завершена ресурсным отказом до GPU. Новая кампания не запускалась.**
Независимый review не подтвердил реалистичное завершение всех оставшихся стадий
за300s. По явному правилу пользователя остановились на GO_DESIGN_ONLY.
Это не kernelFAIL, OOM или доказательство несовместимости BF16.

## Что проверено и сохранено

Прочитаны AGENTS/NOW/STATUS, A002report/nextsteps и strategic direction.
Git изначально чистый. Повторный CPU-аудит A002 PASS:57source/546protected/
482raw hashes,250witnesses, два независимых математических эталона.
Новый manifest защищает1068предыдущих trackedfiles; только три live-документа
NOW/STATUS/research_log допускают обновление. Старые A002claim, raw, checkpoint,
исходники и Triton cache не изменены. Нового claim и GPUworker нет.

[Протокол](../experiments/FOUNDATION-KERNEL-MISSING-001/PROTOCOL.md) и
[config](../experiments/FOUNDATION-KERNEL-MISSING-001/CONFIG.json) фиксируют
минимальную полную матрицу: B1/T64/H2/K=V32, nonzeroh0, два диапазона beta,
FP32chunk gradients→BF16chunk forward/backward→BF16recurrent forward→memory→timing.
Оригинальные формулы,fixtures,tolerances,512MiB/1024MiB/300s сохранены.
Config `execution_authorized:false`, код имеет только CPU inspect/preflight:
путь run/worker отсутствует. Это не подготовленный к исполнению GPUharness.

## Кэш: что можно и нельзя повторно использовать

[Read-only inventory](../experiments/FOUNDATION-KERNEL-MISSING-001/CACHE_REVIEW.json):
462files/82504202bytes,56complete metadata+CUBIN groups,392existing child paths,
все targetcuda/arch89/warp32,Triton3.7.1. Сверены все fileSHA256, ELFmagic и PTX
SM89. 8autotuneJSON — лишь подсказки производительности. 456files потенциально
пригодны;6исключены: cuda_utils.so и5незавершённых dqkwg IR/PTX/source.
Незавершённую компиляцию нельзя объявлять пригодным бинарником.

Завершённых BF16 kernels нет. FP32 backward частично закэширован:dv_local9,
dhu4,dqkwg2; ни dqkwgautotune winner, ни prepare_wy_repr_bwd нет. Повторный
FP32forward предположительно тёплый; BF16 остаётся холодным. Runtime cachehit/miss
не измерялся, поскольку новая GPUкампания не начиналась.

FLA0.6.0/einops0.8.2 wheelSHA256 и405/31RECORD/extracted checks PASS. Версии
Torch2.13.0+cu130,Triton3.7.1,NumPy2.5.4 соответствуют A002. Официальный FLArev
413ad2c655ece57b94bc9ddc51fdbd43cf09d984 не менялся. SM89 подтверждён кэш-метаданными
и предыдущим runtime A002, не новой GPUинициализацией в этом этапе.

Старый кэш только прочитан. Его не копировали/не прогревали/не очищали.
При будущем копировании завершённых групп обязательно перевести абсолютные
`__grp__.child_paths` в новый каталог и проверить hashes; иначе получится скрытое
чтение старого каталога. Реальное reuse определяется официальным Triton hash,
а не совпадением имени kernel. Старый `.so` не включать в список GDNбинарников.

## Почему300 секунд сейчас недостаточно обоснованы

[Расчёт](../experiments/FOUNDATION-KERNEL-MISSING-001/COST_ESTIMATE.json).
A002 прямо зарегистрировала56завершённых compilecalls,243.619205198s суммарно.
По хронологическому сопоставлению CUBINmtime и compiler-end можно оценить семейства:
две dqkwg≈24.049s,9recompute≈67.796s,16h≈76.294s. Название семейства не было
записано старым compiler wrapper; эта атрибуция — оценка, не точный именованный
профиль компилятора.

Для минимальной полной матрицы сценарий≈73новых специализации:7pendingdqkwg,
6WYbackward,возможно1reversecumsum,23BF16forward,35BF16backward,1BF16recurrent.
Autotuner может отсеять кандидатов; это не точное число будущих cachemisses.

| Сценарий | Расчётное время с20s условных накладных расходов |
|---|---:|
| Оптимистические3s/новую компиляцию |239s|
| Среднее A0024.350s/компиляцию |337.575s|
| Учесть известное медленное семейство dqkwg |391.294s|

Ни один сценарий не является измерением нового запуска или доверительным
интервалом. Оснований выбрать оптимистический239s как ожидаемое время нет.
Дополнительные autotuning,queries,checks и cleanup также требуют времени.
Поэтому независимый review отклоняет утверждение «полная матрица реалистично
укладывается с запасом». Не повышать лимит автоматически и не тратить300s,
заведомо рискуя снова не дойти до нужных стадий.

Память по прежней модели укладывается: максимальный T64bound403850240B=
385.1416015625MiB, из них256MiB L2flush+128MiB reserve. До512MiB остаётся
126.8583984375MiB. Это расчёт, не новый observedpeak. Reserved/devicefree/driver
allocations независимы от allocated; runtime/final snapshots всё ещё необходимы.

## CPU preflight и отрицательный результат теста

Четыре прежних T64fixture повторно проверены FP64scan и triangularsolver.
Все output/state и шесть gradienttensor совпадают; максимум разности gradients
между двумя оракулами1.3877787807814457e-17. CUDA не инициализирована, FLA/Triton
не импортированы. Это подтверждает готовность oracle, а не GPUbackward.

Первый запуск новых9+прежних20CPUtests:28PASS/1FAIL. Замороженный A002test
`test_owned_descendants_only` немедленно увидел descendantstateR после отправки
SIGKILL. Rawfailure сохранён. Отправка сигнала и исчезновение дочернего процесса
асинхронны; причина единичного наблюдения окончательно не доказана. Старый тест
и supervisor не меняли. Добавлен отдельный regression с bounded250msнаблюдением
завершения; следующий полный запуск30PASS/3.54s. Дополнительный singleCPUprobe:
childABSENT через0.000176s после cleanup, unrelatedalive, owned[], supervisor0.234s.
Непрерывное мгновенное завершение всех descendants этим не доказано; вопрос нужно
учесть при следующем исполняемом harness. Ошибка не скрыта повторным зелёным логом.

## Статусы и следующее решение

| Стадия | Результат |
|---|---|
| FP32forward | INHERITED_VALIDATED_A002;16/16recurrent и16/16chunk |
| FP32backward/gradients | NOT_TESTED наGPU |
| BF16forward/backward | NOT_TESTED наGPU |
| Новые compilation/cachehit timings | NOT_TESTED |
| Новый peakallocated/reserved,finalCUDAfree | NOT_TESTED |
| Warm steady latency | NOT_TESTED |
| Текущий этап | GO_DESIGN_ONLY |
| Накопленный OVERALL_PRIMITIVE_GATE | PARTIAL |
| Полные A/BmodelGPUиспытания | NO-GO до закрытия missingstages |

Рекомендация: отдельный меньший FP32-only протокол с теми же512/1024/300,
T64/два betaрежима,6gradients,memoryfinalization,warmchunkforward/backward.
Сценарий оставшихся13–14компиляций≈130–170s с условным overhead; это тоже оценка,
требующая нового review. Он не заменит BF16qualification и не даст fullprimitiveGO.
BF16 — отдельная будущая кампания; либо пользователь утверждает новый обоснованный
бюджет полного теста. Ни один из вариантов автоматически не запущен.

**GPT-6:** A002доказательства intact; CPU/cache/dependency аудит выполнен.
Fullmissingstages proposal остановлен независимо доGPU из-за реалистичного JIT
budget. Неизвестные GPUградиенты/BF16/memory/timing не переименованы вPASS.
Нет новых GPUизмерений, training/optimizer/Gate004/seeds/cloud/push.
