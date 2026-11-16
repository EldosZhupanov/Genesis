# GENESIS LAB — фактический статус, 2026-11-16

**MQAR-стенд реализован, пилот завершён и воспроизведён. Полезное обучение извлечению и преимущество GENESIS не показаны.**

Итог: [EXP-001/RESULT.md](experiments/EXP-001/RESULT.md). Живой handoff: [NOW.md](NOW.md).

## Реализовано

В /home/eldos/genesis_lab, ветка research/exp-001-memory: Transformer, DeltaNet, Gated DeltaNet и параллельный Local Attention + GDN, около1.10M активных параметров (разброс<0.4%). RMSNorm/SwiGLU, RoPE/causal SDPA, канонические delta-формулы, normalized keys, sigmoid gates; explicit matrix/conv/KV state и full/chunk/token API. Это reference-модели, а не официальные оптимизированные kernels.

Генератор:4 разных query, overwrite/delayed recall, отдельные RNG-потоки по SHA namespaces train/validation/test, content hashes, отдельный grammar oracle. Runner сохраняет config/Git/source/checkpoint hashes, raw data/predictions/loss/accuracy, время, allocated/reserved CUDA memory, branch diagnostics; отдельно prefill/decode. Legacy GL0, single-query EXP-001, исходные снимки и результаты аудитов сохранены. Snapshot до реализации119c093, внешний backup описан в [intake](experiments/EXP-001/BUILDER_INTAKE.md). Канонические пути — [DEC-002](decisions/DEC-002-mqar-canonical-bench.md). Ising Engine не изменялся.

## Реально запущено

- **43 tests PASS (39.12s)**: CPU/CUDA smoke, причинность, чанки, backward/finite, формула, orthogonal overwrite, oracle, train/save/replay/timeout contracts.
- Калибровка2 шага/семейство + smoke128/2048:24.700s, все4 COMPLETE.
- Seed42 pilot:100 шагов/модель; одинаковые51,200 train tokens/1,600 supervised queries. Тест:38 допустимых task cells,304 ответа/модель; все4 COMPLETE за580.570s <720s.
- RTX4050 Laptop,6,438,780,928 байт VRAM, PyTorch2.13.0+cu130, float32. Серии новых seeds и полного обучения не было.
- CPU checkpoint replay: **1216/1216** ответов точно совпали с GPU,72.576s. Read-only агентная ревизия своим parser подтвердила labels/counts/hashes/budgets. Это не внешний peer review.

| Модель | Test correct | Train s без validation |
|---|---:|---:|
| Transformer | 3/304 | 4.342 |
| DeltaNet reference | 1/304 | 85.012 |
| Gated DeltaNet reference | 4/304 | 88.777 |
| Hybrid | 0/304 | 98.772 |

У всех0/76 sequence EM и0/38 overwritten-key correct. Угадывание value: ожидаемо0.78125%. Эти результаты не ранжируют архитектуры. Parameter matching не равен compute matching; sequential scan не fused GDN.

## Источники и проблемы

Точный составной текст NotebookLM сохранён в [RPT-002](research/reports/RPT-002-notebooklm-user-message.txt) с SHA/provenance. Это один текст; не заявляем получение трёх отдельных документов. RPT-001 остаётся historical placeholder, live NotebookLM не читался и не изменялся.

[audit_001, раздел7](research/audit_001.md#7-дополнение-после-получения-отчёта-и-нового-задания-2026-11-16) разделяет первоисточники/авторские метрики/гипотезы: GDN, Mamba-2, Repeat After Me, SEA survey, ParaTTT; ранее также GKA/GDN2/MIRAS/MatMul-free. Impossibility Triangle отозвана автором: основной theorem не использовать. SEA State–Evidence–Access — обзор, другой источник, чем Sparse SEA. У проверенного repo ParaTTT пока обещание кода;32×inner-loop не сквозное ускорение. Core-1 теперь описан, эффективность не доказана. Его160M/1.3B/7B, Hyena/ParaTTT/MoE/BitLinear не реализовывались.

Ограничения:

- Устойчивого neural recall за100 шагов нет. Причина не установлена; недостаток данных/оптимизации не равен информационной невозможности.
- Один seed; initialization variance и независимое подтверждение отсутствуют. Обучение толькоT128; T2048 проверено на inference.
- Transformer prefill cache V view удерживает лишний QKV buffer:12MiB при2048 вместо компактных K+V6MiB. Оптимизированный вариант не измерен; memory superiority не заявляется.
- Lesions при исходном0/304 не определяют полезность ветвей. Gate0.461 и ненулевые gradients не доказывают причинный вклад.
- Прежний audit-файл получил additive section7. Старый текст сохранён; неточная фраза протокола уточнена в [CORRECTION_001](experiments/EXP-001/CORRECTION_001.md).

## Дальше

Квалифицировать **Transformer на key-dependent recall**: tiny overfit, затем отдельный bounded baseline-only опыт на свежих validation данных с query controls и заранее заданным бюджетом. Не тратить seeds на неподтверждённый режим обучения. До memory claims исправить KV storage. Новый test corpus нужен после изменений, подсказанных пилотом.

Измеренные расходы/оценки — в [RESULT](experiments/EXP-001/RESULT.md):100-step ×3 seeds ≈30–40min;1000-step ×3 seeds ≈2.5–3.5h для всех4 reference-моделей приT128. Это грубые оценки и требует отдельного утверждения; серии автоматически не запускались.

Git: evaluated b5a106b, raw results f05cf81. Push/публикации нет. Команды — [README](experiments/EXP-001/README.md); для повторения новый run ID, старые каталоги не перезаписывать.

## Передача GPT-6

Canonical src/genesis/memory_models.py; protocol/config/analysis frozen b5a106b. 43 tests PASS;4/4 pilot COMPLETE580.570s; CPU replay1216/1216 PASS. Test3/1/4/0 correct из304: no architecture advantage. Raw/checkpoints/audits f05cf81. Cache baseline overretention disclosed. Next: baseline learning qualification, new data/prospective budget; no auto multi-seed/full training/push. [12-section handoff](experiments/EXP-001/BUILDER_HANDOFF.md).
