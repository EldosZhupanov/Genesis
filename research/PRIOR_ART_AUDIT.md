# GENESIS LAB — prior art & novelty audit

Дата: 2026-11-17, Asia/Qyzylorda. База: `068c33fb0ecd32523fe774ddfd86b4a16689f0e6`.
Ветка: `research/prior-art-novelty-audit`. Статус: научный аудит, **не протокол EXP-003**.

## Решение

**Пока нет основания разрабатывать новую архитектуру под заявлением о новизне.**
MQAR, обучение связыванию переменных, исключение отдельных key–value сочетаний,
дельта-память, локальное внимание вместе с GDN и curriculum уже исследованы.
EXP-001/002 остаются полезной квалификацией нашего стенда. Они не установили
архитектурного преимущества и не стали открытием нового механизма памяти.

Продолжение EXP-003 допустимо как явно обозначенное воспроизведение/диагностика
или как отдельный узкий вопрос из §7 после нового протокола. Ни одному текущему
claim не присвоен `POTENTIALLY_NEW`. Это не утверждение, что новых результатов
получить невозможно.

## 1. Объём и правила проверки

Прочитаны основные тексты и экспериментальные разделы семи работ ниже;
проверены приложения с методами, доступные официальные репозитории, конфиги,
генераторы и лицензии. Версии, URL, SHA-256 полученных материалов и SHA кода:
[машиночитаемый реестр](literature/prior_art_audit_20261117.json).
Полные чужие статьи/код в Git не копируются. Чужой научный код не исполнялся;
обучение, веса и внешние датасеты не запускались/не загружались.

Ограничения доступа: OpenReview `YtsX7irxbq` возвращал 403; вместо него прочитана
идентифицированная авторская версия с новым названием. Опубликованный PNAS SI
вернул HTML-защиту вместо PDF: методы сверены с авторским приложением и кодом,
а не выданы за прочитанный publisher SI. Проверка наличия кода не равна
воспроизведению результатов. Для EXP-003 нет замороженного протокола: сравнивается
только рекомендация из `NOW.md` на входном коммите.

Два независимых измерения статуса:

- **Evidence:** проверено в тексте/коде; результат авторов, нами не повторён;
  локальное измерение; неизвестно/ограничен доступ.
- **Novelty:** `KNOWN` — механизм опубликован; `REPLICATION` — наше повторение
  известного вопроса, возможно с другими размерами; `INCREMENTAL` — конкретное
  расширение/контроль; `POTENTIALLY_NEW` — кандидат после проверки ближайших
  аналогов, без гарантии мировой оригинальности; `UNVERIFIED` — недостаточно
  определённости/проверки. Статус новизны не подтверждает эффективность.

## 2. Семь первоисточников

### P1. Zoology: Measuring and Improving Recall in Efficient Language Models

Arora et al., ICLR 2024: [статья](https://arxiv.org/html/2312.04927v1),
[финальный PDF, Appendix E](https://proceedings.iclr.cc/paper_files/paper/2024/file/448fc91f669c15d10364ee01d512cc10-Paper-Conference.pdf).

Авторы ввели MQAR и исследовали recall как источник различий эффективных LM.
На 17 моделях 70M–1.4B они приписывают AR-срезу 82% изученного разрыва Pile
perplexity; input-dependent sparse hybrids закрывают 97.4% этого разрыва.
Это результаты конкретного сравнения, не универсальные коэффициенты.
Синтетика: 100k train/3k test, 2–4 слоя, 64 эпохи, AdamW, четыре LR от
1e-4 до 1e-2, batch зависит от длины/ширины; A100 80 GB.

**Совпадение:** associative recall, несколько queries, сравнение mixers и
гибридов. **Различие:** GENESIS использует явные WRITE/QUERY и supervision на
позиции query key; эти грамматики нельзя объявлять одним датасетом.
Наше сравнение четырёх моделей — воспроизведение направления. Точный joint
stress на unseen bindings и overwrite можно расширить, но сами задачи известны.
Текущий официальный код уже содержит `forgetting_mqar` (latest value) и
`compositional_mqar` (составной ключ); их наличие сейчас не приписывается статье 2023 года.

### P2. Out-of-distribution Generalization via Composition

Song, Xu, Zhong, PNAS 122(6), e2417182122 (2025):
[публикация](https://pmc.ncbi.nlm.nih.gov/articles/PMC11831214/),
[авторская v2 с приложениями](https://arxiv.org/html/2408.09503v2).

Проверяется обучение копированию и гипотеза common bridge representation,
связывающая QK/OV-подпространства и перенос композиционных операций. Результаты
поддерживают эту интерпретацию в изученных моделях, не доказывают её универсальность.
Синтетическая модель: два attention-only слоя, одна голова, d=64, T=64, RoPE;
AdamW LR .001, WD .0005, batch 50. ID-паттерны длины 10–19, OOD — 25;
по 5k evaluation examples. При расчёте copying error исключаются первые четыре
позиции копирования. GPU для этого опыта в проверенных методах не установлен.

**Совпадение:** разнообразие training data, переход от shortcut к правилу,
перенос вне обучающих сочетаний. **Различие:** копирование паттерна не равно
GENESIS key–value overwrite; частичная token error не равна whole-example EM.
Настройка разнообразия данных и curriculum сами по себе не новый вклад GENESIS.

### P3. When Recalling In-Context, Transformers Are Not SSMs

Версионная оговорка: запрошенный [OpenReview](https://openreview.net/forum?id=YtsX7irxbq)
соответствует прежнему названию; прочитана авторская
[Revisiting associative recall in modern recurrent models, v2](https://arxiv.org/html/2508.19029v2),
Okpekpe, Orvieto, 10 October 2025. Решение main-conference review через
недоступный forum не подтверждено; не выдаём submission за acceptance.

Работа показывает чувствительность recurrent recall к LR, глубине и ширине:
некоторые ранее наблюдавшиеся провалы устраняются настройкой. MQAR: словарь 8192,
T=64/128/256/512, 4/8/16/64 ассоциации, 100k/3k, 50 эпох, три seeds,
AdamW и LR sweep; A100 80 GB. Пример copying: при приблизительно 150M параметров
Mamba 24×1024 получает 16%, а 12×1408 — 100%; attention 12×1024 — 100%.

**Совпадение:** baseline qualification и learning calibration EXP-002 необходимы.
**Ограничение:** синтетические задачи и best-tuned настройки, не общий порядок
всех LM. Разделение ролей key/value и точный собственный pipeline требуют кода:
в v2 заявлена публичность, но рабочая официальная ссылка не установлена.
Исправление невыучившегося baseline — квалификация, не новое свойство архитектуры.

### P4. Gated Delta Networks: Improving Mamba2 with Delta Rule

Yang, Kautz, Hatamizadeh, ICLR 2025:
[v3, §3.4, Tables 3–4, Appendix C](https://arxiv.org/html/2412.06464v3).
Каноническая ориентация состояния «value × key»:

\[
S_t=\alpha_t S_{t-1}(I-\beta_t k_tk_t^\top)+\beta_t v_tk_t^\top.
\]

Нормализованные ключи, управляемые запись/забывание и chunkwise WY/UT уже известны.
**H1 = GDN + SWA; H2 = Mamba2 + GDN + SWA**: сама гибридизация опубликована.
Сравнение: 1.3B, 100B FineWeb-Edu tokens, T=4K, SWA=2K. Table 4, retrieval
average при 2K: GDN 30.6, H1 39.0, H2 40.1, Transformer++ 37.0.
Throughput Figure 3 измерен на одном H100; это не замер нашего reference-кода.

**Совпадение:** дельта-память, окно внимания, ablations — прямые предшественники
HYP-001/H1.2. Наш parallel learned gate отличается от чередования слоёв,
но это ещё не доказанная оригинальность или польза. Теоретически меньшее
состояние не доказывает быстрее обучение, меньше полную VRAM или точный
безграничный recall. Последовательный PyTorch GENESIS не представляет скорость
официальных kernels.

### P5. Q-Delta: Beyond Key–Value Associative State Evolution

Park, Kim, Park, ICML 2026, PMLR 306:96722–96739:
[publisher](https://proceedings.mlr.press/v306/park26f.html),
[текст, Eq. 17/19, Appendix B/C](https://arxiv.org/html/2606.08804v1).
Обратная связь от query уже введена:

\[
S_t=\alpha_t S_{t-1}[I-\beta_t(k_t+\lambda_tq_t)k_t^\top]
       +\beta_t v_tk_t^\top.
\]

Авторы обучают 340M/15B и 1.3B/30B FineWeb-Edu, bf16, на 4×RTX Pro 6000
Blackwell. Table 2 average: Q-Delta 47.24/53.47 против GDN 46.01/52.77.
Победа не повсеместна: Table 4 (340M, 2K input) SWDE 31.6 против 29.1,
но SQuAD 52.3 против 56.0. Table 5 learned λ 47.24 против fixed .5 47.20.
Это авторские измерения, не наш replay.

**Граница доказательства:** Lemma 3.1/Theorem 3.2 анализируют ungated update;
нужны βa∈(0,2), равномерный коэффициент сжатия <1 и ограничения дрейфа.
Это не безусловная nonexpansivity всей памяти для deployed α-gated модели.
Обучаемый query feedback известен; gate по норме residual не тождественен ему,
но отдельно нуждается в проверке аналогов и абляции.

### P6. Evaluating Compositional Generalization in Transformers

Pruthi, Yuan, D’Amour, Jensen:
[arXiv:2611.13498v2, 11 November 2026](https://arxiv.org/html/2611.13498v2).
Заголовок присутствует в официальном NeurIPS-2026 download index; отдельное
решение review/publisher proceedings не проверено. Учитываем как свежий preprint.

Авторы контролируют композиции шести функций, module-position coverage,
число hops, разнообразие функций, identity padding и промежуточные ответы.
Малый NanoGPT: три слоя, шесть голов; 100k/10k примеров на композицию,
100–200 эпох, пять seeds; также более крупные модели и Llama-3-8B LoRA.
Table 1 при пороге .01: accuracy .04 при 0% shared equivalence classes
и .70 при 100%; не подменяем их отличающимися числами из описательного текста.
Эквивалентность функций оценивается приближённо по 1000 случайным inputs
и threshold-graph, а не доказывается исчерпывающе.

**Совпадение:** обычный train/test split может скрывать функциональный overlap.
**Различие:** held-out key–value binding GENESIS не тождественна held-out
композиции функций. Статья не доказывает невозможность любой композиционной
генерализации и не определяет причину наших 0/78 без дополнительного опыта.

### P7. How Do Transformers Learn Variable Binding in Symbolic Programs?

Wu, Geiger, Millière, ICML 2025, PMLR 267:67284–67299:
[publisher](https://proceedings.mlr.press/v267/wu25j.html),
[текст и Appendices E–J](https://arxiv.org/html/2505.20896v2).

37.8M, 12 слоёв, восемь голов, d=512, RoPE; программы с 16 assignments
и query, 26 переменных/10 цифр, 1–4 hops. 500k программ: 450k/1k/49k;
15 эпох, AdamW LR 1e-4, batch 64, шесть seeds. Авторы получают >99.9%
на основном тесте и причинными interventions выявляют одновременно tracking
и shortcuts. **Appendix G уже исключает 10% variable–number пар из training**
и проверяет перенос; простая такая проверка EXP-003 не нова.
Аппаратная конфигурация в прочитанном описании обучения не установлена.

**Различия:** autoregressive full-program loss, цепочки присваиваний и значительно
больший масштаб; GENESIS имеет query-only classification и прямые WRITE.
Внешняя length generalization ограничена, в частности first-line heuristic.
Успех на их распределении не обещает успеха нашего маленького baseline.
[Официальный сайт](https://variablescope.org/) даёт анализ; наличие полного
training repo/checkpoints отдельно не подтверждено. Ссылка на HashHop — related
benchmark, не официальный training code этой статьи.

## 3. Код и воспроизводимость

SHA зафиксированы при проверке; ссылки ведут на конкретное дерево. «Есть код»
означает статическую проверку, **ни одна внешняя метрика нами не воспроизведена**.

| Работа | Официальный код / SHA | Что действительно доступно и что мешает replay |
|---|---|---|
| P1 | [HazyResearch/zoology, 1ad20d1](https://github.com/HazyResearch/zoology/tree/1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb) | Apache-2.0; генераторы, training и paper figure configs. Текущее дерево новее исходной статьи; exact historical environment/result replay не проверен. |
| P2 | [JiajunSong629/ood-generalization-via-composition, caa991d](https://github.com/JiajunSong629/ood-generalization-via-composition/tree/caa991dd57286bb313370297bfbf4867bc4a9d9b) | MIT; synthetic config/data/training и LM interventions. Current defaults не автоматически параметры каждого published figure. |
| P3 | Авторский repo не установлен | v2 говорит о публичном коде, но resolvable author link не найден. Zoology upstream не заменяет отсутствующий implementation этой работы. |
| P4 | [NVlabs/GatedDeltaNet, b53d6d3](https://github.com/NVlabs/GatedDeltaNet/tree/b53d6d3a161267432a79c1c04af69fa52bddc921) | NVIDIA Source Code License-NC. README: pretrained weights не выпускаются; released loader — SlimPajama, paper — FineWeb-Edu; retrieval требует отдельных evaluation scripts. Это существенные ограничения exact replay. |
| P5 | [psmiz/Q-Delta, 4afe5b5](https://github.com/psmiz/Q-Delta/tree/4afe5b5146c02acab0e59eb44929e77cfe9c6cf9) | Layers, Triton kernels, configs/launch scripts; внешняя зависимость flame. В checked tree нет checkpoints, полного eval suite и явной лицензии. |
| P6 | [KDL-umass/compositional-generalization-transformers, 657b863](https://github.com/KDL-umass/compositional-generalization-transformers/tree/657b86316466e9369f25a44b5a46d496ea393286) | Генерация, splitting, train/eval/LoRA/plots. Checkpoints и явная лицензия не обнаружены в checked tree. |
| P7 | [variablescope.org](https://variablescope.org/) | Официальная интерактивная демонстрация анализа; полный package независимого train/replay не установлен. Не утверждаем отсутствия кода вообще. |

Версионный нюанс P5: Appendix B задаёт additive bias −.8. Current configs
содержат `lamb_bias=.9`, но код **вычитает** его перед sigmoid: это offset −.9,
не инверсия знака. Exact training initialization требует согласования версии;
мы не объявляем различие доказанной ошибкой алгоритма.

Наличие статьи, исходников и таблиц — три разных уровня evidence. Для full replay
потребуются версии зависимостей, данные, веса/seed и расходы на независимый запуск.
Отсутствие LICENSE не означает разрешение коммерческого копирования; данный
аудит не заимствует реализации.

## 4. Что именно сравнивается с GENESIS

Локальные числа ниже — сохранённые измерения, заново обучение не проводилось.
См. [EXP-001 RESULT](../experiments/EXP-001/RESULT.md),
[EXP-002 RESULT](../experiments/EXP-002/RESULT.md) и
[baseline diagnosis](baseline_learning_diagnosis.md).

| Условие | EXP-001 | EXP-002 | Следствие для сопоставления |
|---|---|---|---|
| Модель | Четыре reference-модели около 1.10M | Тот же Transformer, 1,101,888p, два слоя, d=192 | Не official fused GDN и не 37.8M variable-binding LM |
| Данные | T=128, 128 keys/values, 8/16 ассоциаций | T=32, четыре keys/values, 2/4 ассоциации; часть bindings исключена | Пределы состояния и capacity regimes существенно различаются |
| Loss / ответ | Query-only, same-position классификация | Та же семантика, 275 logits | Не standard next-token full-program loss P7 |
| Обучение | 100 steps, seed42; все четыре около chance | Curriculum, 1000 steps, seed42, fresh data | EXP-001 не дал выученных моделей для архитектурного ranking |
| Контроли | Overwrite и lesions без выученного recall | Primary256/256, query-pairs64/64; held-out queried bindings0/78; overwritten-key17/64 | Narrow learning PASS, общее правило не квалифицировано |
| Стоимость | Сохранённый bounded pilot | Fresh phase34.393125s, peak allocated99.106MiB | Не сравнимо с throughput papers без одинаковых kernels/устройств/работы |

EXP-002 final уже открыт: больше не holdout. Публикационные результаты в этом
аудите не используются для перенастройки frozen checkpoint. Эксперименты имеют
разные tokens, steps, LR search, supervision и hardware; одинаковое количество
параметров не выравнивает вычисления. Нельзя переносить коэффициенты ускорения
или recall accuracy из таблиц статей на наш ноутбук.

## 5. Novelty Matrix

| Наша гипотеза / заявление | Ближайший аналог | Статус новизны | Что подтверждено / чего нет |
|---|---|---|---|
| MQAR различает механизмы памяти | P1, P3 | KNOWN | Известный benchmark; наш generator — инженерная реализация |
| GDN selective overwrite и защита ортогональных ключей | P4, delta-rule literature | KNOWN | Алгебраическое свойство; не гарантия arbitrary learned keys |
| HYP-001/H1.1: ≥15pp GDN над GRU на заданном overwrite-regime | P1/P4; current Zoo forgetting | REPLICATION | Новый порог/размеры не делают новый механизм; у нас не проверено |
| HYP-001/H1.2: ≥5pp hybrid над GDN, меньше KV | P4 H1/H2 | REPLICATION | Broad hybrid claim известен; конкретный threshold не подтверждён |
| Same-layer learned fusion с branch lesions | P4 §5, hybrid literature | INCREMENTAL | Возможно полезная абляция; преимущества и оригинальность gate не установлены |
| EXP-002/H1: Transformer может запомнить tiny/query-dependent lookup | P1/P7 | REPLICATION | Локально подтверждено, не новая expressivity theorem |
| EXP-002/H2: fresh in-domain recall | P1/P3/P7 | REPLICATION | 256/256 в узком режиме; перенос/overwrite gate FAIL |
| План EXP-003: убрать unseen-binding провал training counterfactuals | P7 Appendix G; P2/P6 | REPLICATION | Точная наша постановка отличается; broad scientific question уже исследован |
| Curriculum устраняет recall failure | P2/P3 и F1 ниже | REPLICATION | Не новая training principle; не установлено для наших stress strata |
| Surprise-gate обязательно лучше learned/query gate | P4/P5, memory literature | UNVERIFIED | Точная формула и matched hypotheses не зафиксированы; успех не показан |
| GENESIS Core-1 / «обходит fixed-state capacity bound» | P4/P5, прежний аудит NotebookLM | UNVERIFIED | Нет реализации/результата; finite-state information bound нельзя отменить смешением блоков |
| Q1: matched binding-support geometry | P7/P6/F2 | INCREMENTAL | Узкое расширение с отдельным контролируемым фактором, не мировая novelty claim |
| Q2: query-feedback contraction/retention tradeoff | P5/F3/F4 | INCREMENTAL | Контрпример чрезмерно сильному прочтению есть; улучшения модели нет |
| Q3: certified skipping с положительной чистой экономией | P4/F5 | UNVERIFIED | Достаточная real-arithmetic bound ниже; prior-art frontier и полезность не установлены |

Исторический HYP-001 ошибочно опирался на Impossibility Triangle. Исправление
с отзывом статьи уже находится в [audit_001.md](audit_001.md); старую запись
не переписываем. Независимые capacity statements всегда требуют явных условий
о конечной точности, размере состояния и распределении/точности извлечения.
Ни отказ baseline учиться, ни один successful seed не доказывают такой предел.

## 6. Дополнительные ближайшие аналоги

Это целевое расширение поиска за пределы семи работ, не полный survey всей области.

- **F1:** Boesch, Wee, [Anatomy of Associative Recall…](https://arxiv.org/html/2609.16183v1),
  preprint September 2026, §§3–6,9/App. A–C. Matched-state factorial разделяет
  short convolution, transition и decay; distance curriculum меняет learnability
  при неизменной архитектуре. Toy scale и kernel-free reference ограничивают
  выводы. Это близкий аналог нашей калибровки, не независимое подтверждение GENESIS.
- **F2:** Chang et al., [Characterizing Pattern Matching and Its Limits on
  Compositional Task Structures](https://arxiv.org/html/2505.20278v3),
  v3 March 2026, §3,6/App. F. Functional equivalence задаёт substitution graph
  и coverage; двух-hop sample bound условна для соответствующей модели
  pattern matching. Это **не** универсальный запрет иной generalization.
  Геометрия support и connectivity как принцип уже известны.
- **F3:** [DeltaProduct](https://arxiv.org/html/2502.10297), §4/App. A:
  произведения Householder transitions, spectral/nonexpansive ограничения.
  «Сделать recurrent update устойчивым» само по себе не новый вопрос.
- **F4:** [MemT-1.0](https://arxiv.org/html/2610.26825), Appendix C:
  асимметричный erase в GDN-2 может усиливать возмущения; предложена
  симметризация. Это близкий prior art анализа Q2, хотя оператор другой.
- **F5:** Wang et al., [DeltaDEQ, NeurIPS 2024](https://papers.neurips.cc/paper_files/paper/2024/file/69f5b860d6dc469ac6e52f03866b73c4-Paper-Conference.pdf),
  §4.1/Eq. 5–7: thresholded delta, cached linear products, пропуск малых изменений
  в fixed-point iterations. Сопоставимое качество и FLOP savings не означают
  точный неизменный argmax или GPU wall-time выигрыш для GDN.

## 7. Три вопроса, ещё не решённые нами

Ниже конкретные расширения, а не предложения заново повторить published table.
Они **не являются пререгистрацией**; thresholds, split, budgets и multiple-testing
правило потребуют отдельного freeze до любого нового результата. Новая
архитектура не реализуется. Ближайшие аналоги проверены, мировой приоритет не заявлен.

### Q1. Влияет ли геометрия training bindings при одинаковых частотах?

**Вопрос.** Для одного Transformer меняет ли спектральная связность support
графа unseen-binding accuracy после выравнивания всех key/value частот, числа
bindings, tokens, позиций и ассоциаций? Это отличие от случайного 10% holdout P7
и module-position/equivalence coverage P6/F2.

**Математическое отличие.** G=(K∪V,E_train) — двудольный граф разрешённых пар.
Сравнивать connected degree-matched графы с разным вторым собственным значением
нормализованного Laplacian; не смешивать эффект отсутствующих символов с
геометрией support. Unseen test pairs и история overwrite — раздельные strata.
Случайные relabelings обязательны, чтобы token ID не подменял topology.

**Дешёвый kill-test до обучения.** При прежних четырёх keys/values и исключённой
диагонали support равен K₄,₄ минус perfect matching: все такие 3-regular графы
изоморфны через переименование. Здесь topology contrast невозможен. Сначала
найти и независимо проверить подходящие неизоморфные графы на большем алфавите;
если matched construction нет, вопрос в таком дизайне закрыть.

**Опровержение эффекта.** На новом frozen corpus contrast отсутствует либо
исчезает после relabeling/position/frequency controls; спектральная метрика не
добавляет предсказательной силы сверх этих факторов. Нулевой результат сохранить.
Это проверка data geometry, не доказательство общего algorithmic reasoning.

### Q2. Совместимы ли query-feedback и сохранность других ассоциаций?

**Вопрос.** Можно ли в Q-Delta ограничить усиление возмущений, не потеряв его
текущий-query gain и old-binding recall при equal compute? P5 контролирует
query-associated error при условиях; F3/F4 уже исследуют spectral stability.
Новое узкое сравнение — одновременный retention/overwrite/cost tradeoff именно
query-feedback оператора, не открытие принципа устойчивости.

**Контрпример чрезмерному прочтению, не теореме P5.** Для фиксированных features
положим A=α[I−β(k+λq)kᵀ], k=e₁, q=e₂, β=λ=1/2, α=99/100.
Тогда β kᵀ(k+λq)=1/2 лежит в (0,2), но

\[
A=.99\begin{pmatrix}.5&0\\-.25&1\end{pmatrix},\qquad
\|(0,1)A\|^2=.2475^2+.99^2=1.04135625>1.
\]

Следовательно, сжатие рассматриваемой в P5 ошибки не даёт автоматически
\|A\|₂≤1 для всей памяти. Это elementary single-step calculation, не доказанная
divergence и не воспроизведение/опровержение learning results P5.

**Проверка.** Сначала аналитически разобрать достаточное α\|I−β(k+λq)kᵀ\|₂≤1
и цену контроля, затем только отдельный протокол сравнения с GDN и Q-Delta.
**Kill-test:** constraint либо стирает старые факты сильнее, либо не улучшает
retention при сопоставимом качестве текущего query/полном runtime. Тогда
«более устойчиво» не превращается в «лучше память».

### Q3. Когда можно пропустить ненулевой update и сохранить точный ответ?

**Вопрос.** Даст ли сертификат неизменного argmax положительную чистую экономию
для изолированной GDN-памяти? P4 задаёт recurrence, F5 уже пропускает малые delta;
отличие цели — гарантировать тот же дискретный ответ, а не просто похожее качество.
Margin certificates и lazy updates — известные идеи; поиск их ближайших
GDN-специализаций ещё недостаточен для `POTENTIALLY_NEW`.

**Узкие предпосылки.** Фиксирован общий поток q/k/v/α/β, \|k\|₂=1,
0≤α,β≤1; state error \|S−R\|F≤B. При обычном update B′≤αB.
Если пропустить correction у R, сохранив αR, достаточно

\[
B'\leq\alpha B+\beta\|v-\alpha Rk\|_2.
\]

Это следует из \|I−βkkᵀ\|₂≤1 и triangle inequality. Для линейных logits
z=WSq+b и \(C=\max_i\|W_i\|_2\) каждая ошибка logit не превосходит C\|q\|₂B.
Поэтому measured margin у приближённого readout **>2C\|q\|₂B** достаточно
для того же argmax в точной арифметике. Ничего не обещает при отсутствии margin.

**Kill-test.** Один ложный certificate опровергает корректность реализации.
Даже безопасная схема отвергается как ускорение, если residual, bounds,
branching и fallback стоят не меньше сэкономленного update. Нужны dense update
и дешёвый exact-zero skip baselines, весь wall time. Вычисление Rk уже стоит
O(d²); экономия не следует из формулы. Для floating point необходим учёт
rounding error. Для полной LM features зависят от изменённого состояния:
приведённый сертификат на неё не переносится без нового анализа.

## 8. Рекомендация перед EXP-003

Приоритет — **Q1: сначала проверяемый дизайн данных**, без новой архитектуры.
Он ближе всего к фактическому провалу EXP-002 и может выявить, измеряем ли мы
запоминание разрешённых связок или перенос правила. Проверка графов не требует
обучения; bigger alphabet потребует новой baseline qualification.

Если нужен только working baseline, ограниченный counterfactual/overwrite EXP-003
имеет смысл как `REPLICATION`, без claims об оригинальности. Не смешивать его
с Q1/Q2/Q3 в одном primary endpoint. Q2 и Q3 — отдельные последующие вопросы.
Не выбирать параметры по уже открытому EXP-002 test, не менять правило успеха
после результата. Ранее обнаруженный graceful-timeout defect runner остаётся
отдельным инженерным условием любого следующего запуска.

## 9. Проверка и передача

Существующие протоколы, исходники, checkpoints и результаты не изменены.
На входе проверены 70 защищённых EXP-001 файлов и 108 raw EXP-002 файлов;
все 183 tracked файла в четырёх каталогах экспериментов/результатов отдельно
зафиксированы для финальной проверки. Integrity — не independent reproduction.
Отдельный read-only агент сверил первоисточники GDN/Q-Delta, готовый отчёт и
математику Q1–Q3: **PASS**, блокирующих замечаний нет. Это не внешний peer review.
[Проверки](literature/prior_art_audit_checks_20261117.json) фиксируют также
70/70, 108/108 и 183/183 совпадающих хешей, локальные ссылки, 24 возможных
perfect matchings для Q1 и точную рациональную арифметику Q2. Pytest не
перезапускался: изменения только документальные; прежние 67 tests не выдаются
за новый запуск. `git diff --check` — PASS.

Краткая передача: [PRIOR_ART_GPT6.md](PRIOR_ART_GPT6.md).
Новые training runs, архитектуры и push в эту задачу не входят.
