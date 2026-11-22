# FOUNDATION KERNEL GATE003 A002 — реальные GPU-данные, PARTIAL

2026-11-22. **Одна разрешённая кампания выполнена. Итог PARTIAL по deadline.**
Официальные generic Triton GDN kernels работают на RTX4050/SM89 для проверенного
FP32 forward: обе матрицы recurrent/chunkwise прошли по16 условий. Backward,
BF16, steady-state timing и полная memory qualification пока не подтверждены.
Это не GO полной модели B и не доказательство её преимущества над A.

## Среда и сохранность

Канонический каталог `/home/eldos/genesis_lab`, ветка
`research/foundation-kernel-gate-003-a002`. После изменения прав подтверждены
реальная запись+fsync, `/dev/dxg`, успешный NVIDIA-запрос, CUDAavailable=True,
RTX4050 Laptop и capability8.9. Временной замены репозитория не было.
Предшествующие ENVIRONMENT_NO-GO относились к другому ограниченному executor;
они не были проверкой GDN и не превращаются задним числом в PASS.

Незакоммиченные A001 артефакты сохранены байт-в-байт в291f079/3bf5c7a.
A001 остаётся PARTIAL. Исходный freeze d0fabef, предыдущие thresholds,
EXP-001/002/003, checkpoints и raw evidence не изменены. Пост-аудит A001:
49source+524protected hashes PASS; новый manifest546protected hashes PASS.
Никакого training/optimizer/архитектурных изменений/Gate004/push.

| Поле | Фактическое значение |
|---|---|
| GPU | NVIDIA GeForce RTX4050 Laptop, SM89 |
| UUID | GPU-462b4d1e-8acd-8721-7759-470ae5e4bc33 |
| Driver / CUDA build | 591.62 /13.0 |
| Native driver/runtime API | 13010 /13000 |
| PyTorch / Triton | 2.13.0+cu130 /3.7.1 |
| FLA / einops | fla-core0.6.0 /0.8.2 |
| FLA revision | 413ad2c655ece57b94bc9ddc51fdbd43cf09d984 |

FLA wheelSHA256 b0708b70e0b119cd58a0a5146ea56cb175cef6ed969d8ac60267e3e077ce3ebd;
einopsSHA256 54058201ac7087911181bfec4af6091bb59380360f069276601256a76af08193.
405/31 RECORD/extracted-file checks и pinned versions сверены до импорта.
Пути — `fla/ops/gated_delta_rule/{fused_recurrent,chunk}.py`; backend dispatch,
TileLang/Gluon/TMA/fast-ops отключены. Последовательного Python GPU fallback нет.

## Prospective freeze и независимый review

[A002 amendment](../experiments/FOUNDATION-KERNEL-003/amendments/A002/AMENDMENT.md),
[config](../experiments/FOUNDATION-KERNEL-003/amendments/A002/CONFIG.json),
[prospective R001 correction](../experiments/FOUNDATION-KERNEL-003/amendments/A002/REVISION_R001.md).
Единственная плановая measurement-поправка: NVIDIA query1→3s. Не менялись
математика,32case matrix, beta regimes, dtypes, tolerances, pinned kernels и
лимиты512MiB additional allocated /1024MiB CUDAfree /300s whole campaign.
Унаследованный static bound407392256bytes включает256MiB autotuner L2 flush,
128MiB allowance и live/workspace buffers; это расчёт, не измеренный peak.

Supervisor исправлялся только до GPU. CPU ошибки и замечания review сохранены
в preparation/, включая неудачные прогоны. Проверены запуск/timeout до worker,
partial stdout/stderr, полный deadline, ownership/retirement PID, cleanup,
first-error priority и terminal deadline во время записи итогов. Новые20tests
PASS2.88s; независимо20PASS3.08s; отдельно29inheritedCPUtests PASS9.10s.
Полный historical pytest collection не запускался: там есть GPU/optimizer paths.

Source freeze R001:4a9ed65; независимый PASS_PRE_RUN закоммичен f29de69 до запуска.
Reviewer — read-only agent `/root/a002_supervisor_review`, не внешний человек.
Он проверил source/CPU в своей ограниченной среде, не запускал GPU; фактическая
RTX4050-среда отдельно измерена основным executor. Его sandbox без GPU не является
новым результатом об отсутствии GPU у фактического исполнителя.

## Одна кампания и остановка

ClaimUTC **2026-11-22T10:19:28Z**. Metadata source commit f29de69; чистый Git до
claim; один worker, без retry. Raw commit7561f70, [482-file SHA manifest](../results/foundation_kernel_003/A002/RAW_SHA256.json).

| Время | Источник |
|---|---|
| Полный launcher wall | **280.96s**, GNUtime/LAUNCH_EXIT |
| До WATCHDOG snapshot | 280.504934788s |
| Parent SUMMARY после записи | 280.512410104s |
| Лимит | 300s; work cutoff280s, worker cleanup≤288s |
| Parent exit | 2; terminal hard-deadline marker пуст |

Первое blocking evidence: родительский TimeoutError на абсолютном work deadline,
пока первый backward-вызов компилировал Triton kernel. Worker остановлен,
owned_remaining=[], cleanup_errors=[]. Его WORKER_SUMMARY не появился.
56 compiler invocations завершились: сумма зарегистрированного compiler wall
**243.619205198s**. 57-й начат на272.445339547s и прерван. Это предел времени,
а не доказанный JIT bug, OOM, unsupported SM89 или численное расхождение.

Все110 NVIDIA observations (2before+106during+2after) успешны и уложились в3s;
максимум реконструированного полного observation wall2.542571297s. Это успех
данной кампании, а не установленная причина старого A001 timeout.

## Что реально проверено

CUDA allocation и causal SDPA smoke PASS. FLA импортирован из pinned path.
FP32 recurrent16/16 и FP32 chunk16/16: T16/64/128/256, zero/nonzeroh0,
beta(0,1)/(0,2), output/state, continuation, token steps, suffix causality,
repeat и final-state interface. Имеется ещё gradient_forward witness; завершённых
backward/gradient tensors нет. BF16 и dedicated timing phase не достигнуты.

| Численная проверка | Максимальная absolute error |
|---|---:|
| Recurrent output/state | 5.113856261229621e-7 |
| Chunk output/state | 5.686300261931176e-4 |

192 preregistered journal comparisons PASS. Largest normalized tolerance ratio
0.825949250103334 (<1): критерий `abs(error) <= atol + rtol*abs(reference)`,
поэтому chunk absolute error выше одного только atol5e-4 не означает FAIL.
Допуски не расширялись. Независимый CPU-аудит250witnesses через FP64scan и
triangular solver PASS; расширенная проверка всех отдельных вызовов имеет
maxratio0.8430745616831312 (<1). GPU повторно не запускалась.

Cold first-full invocation: recurrent1.019973316s, chunk137.592945459s.
Они включают JIT/autotuning и **не являются steady-state latency**. Заранее
заданные warmup/repeat timing серии не выполнены; throughput/prefill/decode
performance qualification отсутствует. Сравнения с полной моделью A нет.

## Память: измерено, но не полностью квалифицировано

| Сохранённое наблюдение | Bytes | MiB |
|---|---:|---:|
| CUDA free intake | 5318377472 | 5072 |
| CUDA total | 6438780928 | 6140.5 |
| Intake allocated /reserved | 0 /0 | 0 /0 |
| Максимум сохранённых peak_allocated | 268548608 | 256.10791015625 |
| Максимум сохранённых peak_reserved | 270532608 | 258 |
| Минимум сохранённых CUDAfree | 4510973952 | 4302 |

285 memory snapshots; последнее — gradient_forward. В сохранённых снимках нет
нарушения512MiB allocated/1024MiB free. Но final CUDA snapshot и окончательный
lifetime peak отсутствуют после остановки во время backward JIT. Поэтому финальная
MEMORY_BUDGET qualification **NOT_TESTED**, а не PASS и не OOM. Приведённый peak
не гарантирует максимум вплоть до завершения процесса; driver allocations не
равны PyTorch allocated, reserved не равен allocated. Старый Gate0015120MiB
порог не изменён и не переинтерпретирован.

## Итоговые статусы из подтверждённых событий и witnesses

| Компонент | Результат | Граница вывода |
|---|---|---|
| CUDA_EXECUTION | PASS | allocation+SDPA |
| FLA_IMPORT | PASS | pinned generic implementation |
| RECURRENT_KERNEL | PASS | только FP32 forward matrix16/16 |
| CHUNK_KERNEL | PASS | только FP32 forward matrix16/16 |
| GRADIENTS | NOT_TESTED | backward не завершился |
| BF16 | NOT_TESTED | не достигнута |
| MEMORY_BUDGET | NOT_TESTED | нет final/lifetime verification |
| OVERALL_KERNEL_GATE | **PARTIAL** | не ENGINEERING GO |

Raw parent SUMMARY оставлен неизменным: без worker summary он консервативно
записал NOT_TESTED для компонентов. Это placeholders отсутствующего итогового
файла, не отрицание ранее сохранённых результатов. [EVIDENCE_STATUS](../results/foundation_kernel_003/A002/EVIDENCE_STATUS.json)
отдельно восстанавливает только доказанные FP32 статусы. Никакие raw поля не
исправлялись задним числом. Hard marker/exit reconciled до интерпретации.

## Повторяемость и решение

[CPU auditor](../tools/audit_foundation_kernel003_a002.py),
[independent raw review](../results/foundation_kernel_003/A002/INDEPENDENT_RAW_REVIEW.json),
[artifact README](../results/foundation_kernel_003/A002/README.md).
Без GPU, из корня репозитория:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B tools/audit_foundation_kernel003_a002.py
```

Аудит проверяет57source/546protected/482raw hashes,250witnesses и оба CPU-oracle.
Независимый reviewer также заново воспроизвёл все192journal comparisons.
Не удалять CAMPAIGN_CLAIM и не повторять A002. Gate004 не подготовлен/не запущен:
полный primitive gate не GO. [Следующее предложение](FOUNDATION_KERNEL_NEXT_STEPS_A002.md)
требует отдельного prospective protocol и новой явной GPU-авторизации.

**GPT-6 handoff:** среда восстановлена; реальный FP32 forward official GDN на SM89
подтверждён обеими матрицами. Cold backward compilation не уложилась в work budget.
Gradients/BF16/final memory/timing остаются неизвестными. A обязательный baseline,
B кандидат; архитектурного или языкового преимущества B пока не показано.
