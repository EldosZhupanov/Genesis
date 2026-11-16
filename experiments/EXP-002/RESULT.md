# EXP-002 — baseline обучается, но правило не обобщено

2026-11-17. **Узкая квалификация PASS; устойчивое извлечение на всех условиях FAIL.**
Неизменённый Transformer научился отвечать по query на ограниченном распределении:
primary256/256 и64/64 парных контрфактических запросов. Но на действительно
невиданных связках — **0/78**, после перезаписи ключа — **17/64**.
Это не новая архитектура и не доказательство общего алгоритма ассоциативной памяти.

## Что проверялось и что изменилось

[Протокол](PROTOCOL.md), [диагностика](../../research/baseline_learning_diagnosis.md).
Сохранён исходный EXP-001 Transformer:1,101,888 параметров,2 слоя,d192,4 головы,
FFN608,RMSNorm,RoPE,causal SDPA,275 logits. Новые только данные и инструмент EXP-002.
Ни одна из70 защищённых зависимостей/артефактов EXP-001 не изменилась.

Ответ классифицируется на **позиции ключа QUERY**, после всех WRITE, без answer-token
во входе и без next-token shift. Loss только на выбранных query positions.
24 новых теста проверяют mask/shift, независимые RoPE и causal softmax,
future perturbation, full/streaming endpoint, overwrite/oracle, splits/seal,
backward/finite, отказ по ресурсам и сохранность failed phases. Полный suite:
**67 PASS,41.75s** до source freeze; CPU/CUDA smoke пройдены.
Сдвиг/маска/RoPE/разметка как причина EXP-001 **не обнаружены**.

## Tiny overfit — диагностическое запоминание

16 фиксированных примеров,8 одинаковых контекстов с двумя разными query/ответами,
4 значения с равной частотой. **16/16 на20-м шаге**,8/8 исходных пар.
Train1.887687s без validation; tiny phase2.122516s.
Контроли frozen tiny weights: query24/24, order16/16,
перестановка значений0/16, overwrite0/16, новые ordered combinations2/8.
24 query пары включают8 обученных и16 производных контролей; это не24 независимых
новых контекста. Constant4/16 и key-only4/16 не объясняют16/16.
Запоминание есть; переноса правила на этом этапе нет.

## Ограниченная exploratory calibration

Все arm — init42,AdamW,clip1,float32,batch16; меняется один фактор из таблицы
протокола. Валидация128 свежих последовательностей/256 ответов,A2/A4,T32.
Ниже **tuning validation**, а не final test или сравнение архитектур.

| Arm | Завершённые шаги | Correct | Job wall s |
|---|---:|---:|---:|
| base | 1000 | 226/256 | 33.506 |
| lr_low | 1000 | 254/256 | 32.420 |
| lr_high | 1000 | 160/256 | 32.880 |
| steps | 2000 | 226/256 | 64.497 |
| pool | 1000 | 173/256 | 31.871 |
| density | 1000 | 207/256 | 34.797 |
| curriculum | 1000 | 256/256 | 33.546 |
| length | 1000 | 192/256 | 32.286 |
| keys | 1000 | 131/256 | 33.672 |
| values | ≥800 сохранено; итог неизвестен | нет final score | censored |

Внешний лимит365s остановил процесс с exit124; внутренний deadline360s не обеспечил
полное сохранение последнего arm и metadata. [INCIDENT_001](INCIDENT_001.md)
сохраняет дефект инструмента. У `values` только периодический history до800;
точное число выполненных шагов/полный wall time неизвестны. Нет checkpoint или
итогового score. Промежуточное наблюдение не участвует в выборе.
Девять COMPLETE arm проверены; их суммарные job wall329.474050s не являются полным
временем calibration. Бюджет не продлевался, повторов не было.

Прежнее правило max final validation/earliest-ID применено к9 COMPLETE:
**curriculum**,LR.001,1000steps,A2→A4. Selection восстановлена без model computation,
отдельно записана и закоммичена. `all_complete=false`; никакой10/10 PASS.
Это описательный screening с ресурсным цензурированием; причинные универсальные
выводы о гиперпараметрах из него не следуют.

## Fresh training, frozen weights, final test

Tiny/calibration/fresh/final seeds22001/23001/24001/25001; init42 единственный.
Train/val streams разделены SHA namespaces; exact-content overlaps исключены.
Curriculum имеет1024 примера A2 и1024 A4; draw with replacement по500steps/стадию.
С нуля на fresh pool:1000steps,512,000tokens,32,000 supervised queries.
Train33.643081s без validation; job34.332344s; phase34.393125s.
Fresh validation256/256; checkpoint не выбирался по ней — использован фиксированный
последний шаг. Peak allocated train103,920,640bytes =99.106MiB;
peak reserved117,440,512bytes =112MiB. Это PyTorch allocator, не весь процесс/VRAM.

Final data640 последовательностей/1280 ответов сгенерированы и committed **до
обучения**, procedural seal, не криптографическое ослепление. Веса и selection
committed до первого scoring. Final evaluation0.988111s, phase1.265542s;
peak allocated83,439,616bytes, reserved113,246,208bytes. Это one-pass diagnostic
время, без утверждения throughput superiority; отдельных prefill/decode замеров
EXP-002 не добавляет.

| Final stratum | Correct queries | Accuracy |
|---|---:|---:|
| primary_A2 | 128/128 | 100.00% |
| primary_A4 | 128/128 | 100.00% |
| query | 128/128 | 100.00% |
| values | 74/128 | 57.81% |
| order | 128/128 | 100.00% |
| overwrite | 81/128 | 63.28% |
| new_bindings | 49/128 | 38.28% |
| long | 115/128 | 89.84% |
| keys128 | 62/128 | 48.44% |
| values128 | 7/128 | 5.47% |

Общий составной score900/1280=70.3125%; sequence EM350/640.
Strata/control rows коррелированы, поэтому суммарный score не независимая репликация.
Primary256/256; random expectation64/256=25%; train-most-frequent constant57/256
(22.265625%); train key-only79/256 (30.859375%); dictionary256/256.
Во всех1280 dictionary answers правильные: это независимый parser/oracle, не neural
baseline с измеренным временем. Общие constant270/1280,key-only305/1280,
random expectation289/1280 (activeV меняется).

Парные query:64/64 **оба** ответа правильны,64/64 prediction changed при изменении
только последнего query key. Registered H1 и H2 PASS; primary−constant=199/256.
Registered all-strata gate FAIL; long115/128 ниже90% (нужно116).

`keys128` и `values128` расширяют алфавит относительно выбранного обучения K4/V4,
включая не обучавшиеся в этой роли token IDs. Это zero-shot стресс, а не оценка
качества после обучения на полном алфавите; не делать из него capacity claim.

### Разделение критических ошибок (post-hoc descriptive)

[Raw partitions](../../results/EXP-002/run001/final_control_diagnostics.json),
скрипт [exp002_controls.py](../../scripts/exp002_controls.py) добавлен **после**
scoring. Он не меняет frozen metrics, thresholds или выбор модели.

- `new_bindings`: **0/78** queried bindings, исключённых из обучения;49/50 на
  остальных связках. Поэтому49/128 не означает38% успеха на новых связках.
- `overwrite`: **17/64** запросов к перезаписанному ключу;64/64 к неизменённому.
  Поэтому81/128 не означает63% корректных обновлений.
- `values`:1/52 на возникших held bindings;73/76 на seen bindings. Этот контроль
  одновременно проверяет перестановку и перенос на часть невиданных связок.

Модель использует query и часть контекстной информации, но результат совместим
с выученным ограниченным набором key/value-связок. Свободное композиционное
копирование и правило latest-write-wins не квалифицированы.

## Воспроизводимость, freeze и проверки

- Entry69e1f8e; source/config/analysis5e2738b; data/seal19c9206.
- Tiny/calibration/selectiond979cc5; fresh weightsfc8f54a; raw final evidencec612de0.
- Checkpoint SHA256 `ba1c899ec47644a929b974ebffdb6138803711318b352b7ec93f44aeeb14ef0c`.
- Seal SHA256 `0089b5daaab948970453d758428ff822c886925b20a82c12082b1079fd11aec3`.
- [Execution record](../../results/EXP-002/run001/execution_record.json),
  [raw manifest](../../results/EXP-002/raw_manifest.json).
- Python3.12.13,PyTorch2.13.0+cu130,CUDA13,RTX4050 Laptop6,438,780,928bytes,
  driver591.62,float32,TF32off,deterministic,CPUthreads2.
- Frozen audit PASS:10,512 development examples,70 protected files,9 complete
  calibration jobs+tiny+fresh,640 final examples/1280 independently parsed labels.
  **1280/1280 CPU argmax replay совпали**, audit4.903481s.
- Отдельный read-only agent собственным parser/counts проверил результат и freeze
  chronology. Это независимый агентный контекст, не внешний peer review.

```bash
.venv/bin/python experiments/EXP-002/audit.py results/EXP-002/run001 --stage final --replay-cpu
.venv/bin/python scripts/exp002_controls.py results/EXP-002/run001/final/predictions.json
```

Оригинальные artifacts не перезаписывать. Для нового обучения нужны новый run ID,
новые splits/freeze; этот final test уже открыт. Команды фаз/лимиты в execution record.
Никаких новых seeds, гибридов, полного обучения или push не было.

## Вывод и следующий вопрос

Ответ на центральный вопрос **да, на узком распределении**: существующий
Transformer способен учиться key-dependent recall. Это опровергает объяснение
«baseline принципиально не обучается». Единственная причина старого EXP-001
не установлена: одновременно изменились алфавиты, длина, число связок, supervision
и бюджет. Полный режим128keys/128values,T128,A8/16 всё ещё не квалифицирован.

Рекомендуемый следующий отдельный вопрос: какое минимальное изменение
**обучающих данных**, без изменения Transformer, устраняет зависимость от
знакомства со связкой и учит latest-write-wins? Нужен новый prospective протокол,
контрфактическое обучение и новый нетронутый тест. Сначала квалифицировать это;
сравнение гибридов и многосидовые серии сейчас не запускались.
