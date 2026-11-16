# GENESIS LAB

Небольшая лаборатория проверки нейронной памяти. Новая архитектура и её
превосходство пока не доказаны. Текущее состояние: [NOW.md](NOW.md),
[GENESIS_STATUS](GENESIS_STATUS.md).

Последний эксперимент — [EXP-002: baseline learning](experiments/EXP-002/RESULT.md).
Неизменённый Transformer: tiny 16/16, основной тест 256/256, смена query 64/64.
Но невиданные связки дали 0/78, перезаписанный ключ — 17/64: общее правило
не освоено. CPU replay 1280/1280 PASS. [Протокол](experiments/EXP-002/PROTOCOL.md),
[handoff](experiments/EXP-002/BUILDER_HANDOFF.md).

Предыдущий четырёхмодельный [EXP-001](experiments/EXP-001/README.md) сохранён:
Transformer/DeltaNet/Gated DeltaNet/Hybrid. Его отрицательный
[пилот](experiments/EXP-001/RESULT.md) остаётся неизменным; преимущество гибрида
не установлено. Разделы GL0 ниже описывают прежний отдельный стенд.

## Прежний GL0: команды воспроизведения

Python3.12, локальная `.venv`, PyTorch с CUDA. Зависимости окружения сохранены в
`requirements-lock.txt`. В этой среде установка выполнена из uv cache.

```bash
cd /home/eldos/genesis_lab
.venv/bin/python -m pytest -q
timeout --kill-after=5 1000 .venv/bin/python -m genesis_lab.run --config configs/smoke.json --out results/my_smoke --device cuda
.venv/bin/python -m genesis_lab.analyze results/my_smoke
.venv/bin/python tools/replay_checkpoints.py results/my_smoke --device cuda
```

Исходники и config должны быть закоммичены, рабочее дерево чистое.
Каталог результата должен быть новым: предыдущие наблюдения не перезаписываются.
`configs/pilot_draft.json` — дорогой НЕЗАПУЩЕННЫЙ черновик, не подтверждающий протокол.
Перед его запуском нужен отдельный протокол исследования и квалификация обучения.
При отсутствии GPU можно явно указать `--device cpu`; время будет другим.

## Что реализовано

| Модель | Механизм | Существенное ограничение |
|---|---|---|
| Transformer | 2 слоя causal self-attention + FFN | Полный контекст, без KV-cache API |
| GRU | 2 рекуррентных блока | Сжатое состояние может терять связи |
| SelectiveSSM | Вход-зависимая диагональная рекурсия | Учебный baseline, **не Mamba-2**; Python scan |
| HGM | Local attention + GRU + sigmoid gate | Обе ветки вычисляются; gate не экономит вычисления автоматически |

Вся реализация — `genesis_lab/models.py`, единый запуск — `genesis_lab/run.py`.
HGM окно реализовано плотной маской: это корректная семантика локального внимания,
но не оптимизированное sparse attention. Нет streaming API и доказанной экономии
памяти. GRU/SSM сбрасывают скрытое состояние между независимыми примерами.

## Честное сравнение

Генератор `data.py` выдаёт WRITE/key/value, шум, QUERY/key; ответы парсит независимый
словарный oracle. Начальные веса меняются по seed, примеры одинаковы между моделями.
Ширины выбираются только по числу реально используемых параметров. Одинаковое
число параметров или токенов **не означает одинаковую вычислительную стоимость**.

Сохраняются параметры, config/source/git hashes, все train losses, data hashes,
предсказания и метки каждого примера, диагностическое время и пиковая CUDA память.
Малые smoke-чекпойнты внутри каталога результата, с хешами и запретом перезаписи.
Для больших будущих запусков потребуется отдельная политика хранения. JSON выбран ради простоты и аудита;
Rust/CUDA/Parquet/SQLite будут оправданы только конкретной обнаруженной нуждой.

Начальный тест — single-query associative recall. Он не доказывает рассуждение,
обучение языку, бессрочную память, AGI или преимущество над опубликованными SSM.
Механизм имеет близкие аналоги: [обзор](research/PRIOR_ART.md).

## Документы

- [Аудит SG-GDN другого агента](research/HYPODIVE_TRIAGE.md) — контрпримеры и границы выводов.
- [Материалы для NotebookLM](research/NOTEBOOKLM_BRIEF.md) — первоисточники и запрос для поиска аналогов.

- [Протокол GL0](research/PROTOCOL.md) — технические критерии, лимит и ограничения.
- [Спецификация](research/HYPODIVE_BUILDER_INTAKE.md) — формулы и инварианты.
- [Результат GL0](research/GL0_RESULT.md) — 12 завершённых запусков; обучение памяти не установлено.
- [Передача на проверку](research/HYPODIVE_BUILDER_HANDOFF.md) — код, проверки, коммиты и ограничения.

Еженедельный обзор литературы автоматически не настроен. Удалённый Git-репозиторий
и публикации не создавались. Ising Engine не требуется для запуска лаборатории.


## Историческая интеграция RESEARCH INFRASTRUCTURE 001

Следующий текст описывает прежний этап; актуальные исполнения EXP-001/EXP-002
отражены в GENESIS_STATUS и RESULT соответствующего эксперимента.

Оценка того этапа — [TASK 002 audit](research/audit_001.md). В прежнем реестре найдены
ошибки, включая отозванную теорему. Дизайн того этапа задавал
[AMENDMENT-001](experiments/EXP-001/AUDIT_AMENDMENT_001.md). Позднее исполнение
зафиксировано в RESULT EXP-001. Три отдельных полных отчёта NotebookLM не получены;
полученный составной текст сохранён в RPT-002, см. audit_001,раздел7. Указанные ниже
прежние документы сохранены для происхождения работы, а не как подтверждение
всех их утверждений.

В репозиторий без изменения замороженных артефактов `GL0` интегрирована полная исследовательская структура:

- [`GENESIS_STATUS.md`](GENESIS_STATUS.md) — сводный статус лаборатории, список проверенных/непроверенных источников, план `EXP-001` и резюме для GPT-6.
- [`research/reports/RPT-001-foundation-architecture-review.md`](research/reports/RPT-001-foundation-architecture-review.md) — контейнер отчёта NotebookLM (`NOT VERIFIED`, ожидает вставки полного текста от пользователя без реконструкции по памяти).
- [`research/sources/VERIFICATION_REGISTRY.md`](research/sources/VERIFICATION_REGISTRY.md) — научная верификация 9 ключевых утверждений и 12 архитектур по первоисточникам (`VERIFIED`, `AUTHOR-CLAIM`, `UNVERIFIED`, `CONTRADICTED`).
- [`research/literature_matrix.csv`](research/literature_matrix.csv) и [`research/research_log.md`](research/research_log.md) — сравнительная матрица архитектур и журнал исследований.
- [`src/genesis/exp001_models.py`](src/genesis/exp001_models.py) и [`src/benchmarks/associative_recall.py`](src/benchmarks/associative_recall.py) — модульная реализация `CausalTransformer`, `GRU`, канонического `GatedDeltaNet` и гибрида `HybridTransformerGDN` + генератор `OverwriteRecallTask`.
- [`experiments/EXP-001/PROTOCOL.md`](experiments/EXP-001/PROTOCOL.md) и [`experiments/EXP-001/test_exp001_minimal.py`](experiments/EXP-001/test_exp001_minimal.py) — технический план, оценка ресурсов и минимальные тесты `EXP-001` (без запуска полного обучения).
