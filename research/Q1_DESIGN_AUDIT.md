# Q1 — аудит возможности topology-controlled эксперимента

Дата: 2026-11-17. Ветка: `research/exp-003-topology-design`.
Исходное состояние чистое, база `4b3e1da`. Предыдущий
[PRIOR_ART_AUDIT](PRIOR_ART_AUDIT.md), EXP-001/002 и checkpoints не изменены.

## Вердикт

**GO — корректный контролируемый дизайн данных существует.** Найдены два
связных неизоморфных 3-регулярных графа с 5 ключами,5 значениями,15 рёбрами.
Для них построены точно совпадающие одномерные/позиционные частоты обучения,
одинаковый запланированный объём работы и общий evaluation corpus.

Это **не GO на обучение прямо сейчас**, не результат нейросетевого сравнения
и не доказательство влияния спектральной щели. Полный joint key–value histogram
изменяется по определению; при фиксированных всех совместных частотах изменить
support-граф невозможно. Изолируются односимвольные частоты, но не все формы
условного частотного запоминания. Свойства более высокого порядка ещё смешаны.

Источник инструмента/черновика: `d17930a`; сохранённые CPU-данные: `661b815`.
[Инструмент](../experiments/EXP-003/graph_design.py),
[PROTOCOL_DRAFT](../experiments/EXP-003/PROTOCOL_DRAFT.md),
[design.json](../results/EXP-003/design_001/design.json),
[metadata](../results/EXP-003/design_001/metadata.json).
Только Python/NumPy/NetworkX; CLI не импортирует PyTorch, модель или optimizer.

## 1. Конструкции и доказательство различия

Обе доли индексированы 0…4. Пусть U=K×V. Удаляем:

- A: R_A={(i,i),(i,(i+1) mod5):i=0…4}, то есть C10.
- B: R_B=({0,1}×{0,1}) ∪ {(2+r,2+(r+z) mod3):r=0…2,z∈{0,1}}, то есть C4⊔C6.
- Обучающие графы: E_A=U∖R_A, E_B=U∖R_B.

| Показатель | A | B |
|---|---:|---:|
| Ключи / значения / рёбра | 5 / 5 / 15 | 5 / 5 / 15 |
| Степени в каждой доле | [3,3,3,3,3] | [3,3,3,3,3] |
| Компоненты | 1, все10 вершин | 1, все10 вершин |
| Диаметр | 3 | 3 |
| λ₂ нормализованного L | 0.460655337083 | 0.333333333333 |
| Алгебраическая связность обычного D−A | 1.381966011250 | 1.000000000000 |
| Размерность пространства циклов m−n+c | 6 | 6 |
| Простые циклы длины4 / 6 / 8 / 10 | 5 / 15 / 25 / 8 | 6 / 12 / 24 / 12 |
| Неупорядоченные расстояния: d1 / d2 / d3 | 15 / 20 / 10 | 15 / 20 / 10 |
| Расстояния между разными долями: d1 / d3 | 15 / 10 | 15 / 10 |

Взята обычная конвенция **L_norm=I−D⁻¹ᐟ²AD⁻¹ᐟ²**. Спектры с кратностями:

```text
A: 0,
   0.460655337083 (×2), 0.793988670417 (×2),
   1.206011329583 (×2), 1.539344662917 (×2), 2
B: 0, 0.333333333333, 0.666666666667 (×2),
   1 (×2), 1.333333333333 (×2), 1.666666666667, 2
```

NetworkX VF2 проверяет перестановки внутри каждой доли с `node_match(part)`:
**isomorphic=False**. Без атрибутов долей результат также False. Независимый
точный invariant — число 4-циклов 5≠6, дополнительно пересчитанное через пары
соседств ключей. Поэтому вывод не основан на отличающихся массивах смежности
или округлённых eigenvalues. Все простые циклы перечислены, а не подменены
одним cycle basis. Проверяющий агент сверил их через `nx.simple_cycles`.

У B есть twin keys0/1 и twin values0/1; у A таких пар нет. Этот фактор сохранён
в descriptor и явно считается смешанным со спектральным контрастом.

## 2. Какая минимальная размерность нужна

Ответ зависит от дополнительных ограничений; **5+5 не абсолютный минимум**.
Точный ограниченный перебор и witnesses находятся в `design.json/minimum_catalog`.

| Класс простых двудольных графов без изолированных активных символов | Минимальный найденный/обоснованный размер | Основание |
|---|---|---|
| Разрешена несвязность, равные доли | 3+3 | Неизоморфная пара уже при степенях [1,1,2] с каждой стороны; оба графа имеют2 компоненты |
| Требуется связность, доли могут различаться | 3+4 | Witness с K:[1,2,3],V:[1,1,2,2],6рёбер; все512 матриц3×3 проверены, связной пары там нет |
| Связные графы с равными долями, степени могут различаться между вершинами | 4+4 | Witness K/V:[1,1,2,3],7рёбер; перебор4×4 остановлен на первом подходящем witness |
| Связные регулярные графы, равные доли, одинаковая экспозиция каждого ребра и равномерные индивидуальные маргиналы | **5+5** | Приведённая пара3-регулярных графов; меньшие размеры исключаются классификацией ниже |

Если одна доля имеет размер≤2, числа столбцов степени1/2 и степени строк
определяют граф с точностью до переименования; отдельной пары меньшего суммарного
размера не возникает. Для регулярных равных долей n≤4: d=n даёт полный граф;
d=1 связен только при n=1; d=2 связен только как C₂ₙ; оставшийся n=4,d=3 —
K4,4 минус perfect matching, единственный с точностью до изоморфизма.

**Почему выбран5+5:** связность, одинаковые расстояния и одинаковая экспозиция
каждого ребра достигаются без degree-dependent weighting. Малые отрицательные
результаты сохранены, их условия не ослаблены для объявления успеха. Нерегулярный
вариант4+4 возможен, но не используется как незаметная замена выбранного дизайна.
Для uniform marginals с дополнительными весами на рёбрах действуют другие условия;
минимальность5+5 на этот более широкий класс не заявляется.

## 3. Генератор и точный баланс обучения

Сохранены ID frozen Transformer: WRITE1,QUERY2,keys3…7,values131…135,
noise259…274; полный словарь275. Длина32, две записи с **разными ключами**,
две supervised queries. Значения могут совпадать. Target классифицируется на
текущей позиции query key; next-token shift и ответ во входе query отсутствуют.

За один balanced cycle берутся все15×12=180 упорядоченных пар допустимых
рёбер с разными ключами, оба query orders и оба layout: **720 примеров**.
Маркерные позиции записей/query: (0,6)/(24,30) и (3,12)/(22,28).
Noise и перестановка индексов общие между arms, но namespace train/validation
разделён. Каждый720-примерный блок перемешивается целиком; token names не меняются.

| Величина за цикл и на arm | A | B |
|---|---:|---:|
| Примеры / токены / queries | 720 / 23,040 / 1,440 | 720 / 23,040 / 1,440 |
| Записи каждого отдельного key/value | 288 / 288 | 288 / 288 |
| Общее число появлений каждого key во входе, включая query | 576 | 576 |
| Labels каждого значения | 288 | 288 |
| Экспозиций каждого допустимого ребра | 96 | 96 |

Проверяется **весь token-by-position histogram**, labels, query-key частоты,
association counts и расстояния от факта до query. Не только ожидания RNG.
Пример распределения fact-query расстояний:
{9:180,15:180,17:180,18:180,23:360,24:180,29:180} в обоих arms.
Noise не обязан быть идеально равномерным, но его реализованные частоты совпадают.
Точное равенство гарантировано для полных balanced blocks, не каждого minibatch.
Сэмплирование с возвращением или ранняя остановка одного arm нарушили бы контракт.

## 4. Unseen binding, overwrite и leakage

Общие seen пары: **13**. Общие held пары: **8**:
{(0,0),(0,1),(1,1),(2,2),(2,3),(3,3),(3,4),(4,4)}.
Все отсутствуют среди **любых training writes** обоих arms, а не только labels.

Оба arm используют один и тот же evaluation object с одинаковыми байтами/метками:

| Suite | Последовательности | Назначение |
|---|---:|---|
| Полный shared lookup | 2,000 | 20 ordered key pairs×25 value assignments×2 orders×2 layouts;4,000 labels |
| Primary unseen stratum внутри lookup | **656 query cells** | Queried binding common-held, другая ассоциация common-seen; все8 held pairs представлены |
| Same-query value counterfactual | 192 / **96 пар** | Меняется ровно один write-value token; query тот же, правильный focus answer меняется |
| Overwrite_seen | 160 | Новое значение — другая common-seen binding |
| Overwrite_unseen | 160 | Новая binding common-held; исходные записи common-seen |

Primary cells — явный subset, **весь lookup suite не называется unseen**.
Шесть held bindings имеют по80 primary cells, (1,1) и (4,4) — по88;
поэтому prospective primary metric — macro average по8bindings, а не скрыто
взвешенный общий accuracy. Counterfactual возможен для abstract keys0,2,3
(два общих held значения); его ограниченное покрытие3/5 не скрыто.

Перезапись добавляет третью запись, сохраняя две уникальные ассоциации, длину32
и две queries. Последнее значение отлично от первого. Seen/unseen overwrite
разделены, но оба являются OOD diagnostics: в этом training regime нет overwrite.
Их провал сам по себе не доказывает topology effect или дефект Transformer.

Независимый алгоритмический oracle разбирает **сериализованные токены**, проверяет
грамматику и ищет последнюю предшествующую запись запрошенного ключа. Он не
использует внутренний memory-dict encoder для проверки labels. Проверены
**10,784 базовых labeled queries**, плюс преобразованные корпуса10relabelings.
Другой read-only агент отдельно пересчитал16,544 метки расширенной2cyclefixture.

Проверки leakage разделены:

1. Exact-content hashes train∩validation, train∩test и validation∩test пусты.
2. Каждая train/validation write принадлежит разрешённому E своего arm.
3. Primary query binding принадлежит complement обоих E; остальные seen test
   cells отмечены controls и не выдаются за heldout.
4. Metadata target/position/hash сверяются с токенами; сдвиг/искажение label,
   injected held train edge и копирование train input в test ловятся тестами.

Held binding закономерно присутствует как факт **в evaluation context** — без
этого не было бы задачи извлечения. Это не training leakage. Одинаковые тесты
между arms тоже намеренны. Все эти fixtures уже открыты разработчику и не могут
стать запечатанным final test будущего обучения.

## 5. Случайные переименования и compute control

Проверены10 независимых permutations ключей и значений, seeds1101…1110.
**Одна permutation заморожена на весь replicate**, используется в обоих arms,
train/validation/tests и всех cycles. Для каждого случая повторно проверены
изоморфность с исходным графом, неизоморфность A/B, спектр, oracle, support,
частоты и отсутствие leakage. Произвольные новые имена каждый cycle запрещены:
union рёбер тогда мог бы обучить held пары.

Реализованный checker prospective budget сравнивает все поля и внутреннюю
согласованность. Proposal на один arm:20balanced cycles,14,400examples,
**460,800tokens,28,800labels,900steps,batch16,T32**; неизменённые
1,101,888 parameters/2layers/d192/heads4/FFN608/V275. Тест также сверяет число
параметров с реальным CPU model constructor без forward/optimizer.

Это равенство предъявленной работы и operation shapes, **не измеренное равенство
GPU времени, энергии или VRAM**. AdamW/device/precision/checkpoint/tuning rules
потребуют финального freeze перед learning. При timeout незавершённый arm
сохраняется как incomplete; нельзя продлить только его и сравнить как equal cost.

## 6. Что могло бы стать измеримым результатом

Один directional candidate в черновике: A−B≥5pp по common-unseen binding-macro
accuracy при фиксированной работе. Это гипотеза, не измеренный эффект.
Порог и анализ ещё требуют отдельной пререгистрации до learning.

Сначала оба baseline должны научиться fresh ID recall на новом алфавите.
Потом нужен paired contrast на заранее frozen blocks с различными relabelings/
initializations и новым sealed test. Нельзя считать сотни коррелированных queries
независимыми replicates или выбирать самый удачный seed.

Ближайшие простые объяснения и конкуренты:

- Uniform value predictor имеет expected accuracy1/5.
- Per-key training-frequency mode всегда выбирает seen value и не решает
  common-unseen binding; marginal-only predictor не различает arms по обучающим
  маргиналам. Детерминированные tie-breaking правила должны быть зафиксированы.
- **Зная только training support**, uniform выбор одного из2не seen значений уже
  даёт expected1/2 на unseen. Поэтому один высокий unseen score недостаточен.
- Детерминированный predictor, игнорирующий context, не может правильно ответить
  на обе стороны same-query counterfactual с разными targets. Для независимых
  случайных предсказаний pair probability не равна нулю; нулевой bound на них
  не распространяется. Алгоритмический словарный oracle решает задачу точно.

Воспроизводимый directional macro contrast, сохраняющийся при переименовании
и сопровождающийся content-sensitive counterfactual contrast, исключил бы
объяснение **только отдельными маргиналами или постоянным ответом по ключу**.
Он ещё не отделил бы λ₂ от циклов/twins/всех conditional-frequency механизмов.
Null/negative contrast тоже сохраняется и не ведёт к смене метрики после теста.

## 7. Оставшиеся смешанные факторы

- Циклы, twins, спектральные векторы, локальные пересечения соседств, число
  альтернативных walks и автоморфизмы меняются одновременно. Два графа не
  позволяют регрессионно/каузально выделить вклад eigenvalue.
- Joint support и P(value|key) — сама интервенция; их выравнивание уничтожило бы
  контраст. Это сильнее оговорки об одинаковых unigram frequencies.
- Все association histories короткие (A=2,T32), позиции из двух шаблонов;
  перенос на много-hop программы/язык не проверяется.
- Counterfactual eligibility только3abstractkeys; после consistent relabeling
  меняются physical IDs, но это не добавляет missing abstract cases.
- Test collocations не обязаны повторять training higher-order statistics;
  evaluation bytes одинаковы между arms, но отсутствует утверждение полного ID.
- Equal parameters/shapes не устанавливают equal runtime. Learning не измерен.

## 8. Ближайшие работы и новизна

Продолжаем [предыдущий audit](PRIOR_ART_AUDIT.md), не редактируем его историю.

| Первичный источник | Ближайший известный механизм | Отличие текущего дизайна / предел вывода |
|---|---|---|
| [Wu et al., ICML2025, Appendix G](https://arxiv.org/html/2505.20896v2) | Исключение10% variable–number combinations | Мы не повторно объявляем unseen-binding learning новым; контролируем degree/position margins и common test между nonisomorphic supports |
| [Chang et al., 2505.20278v3, §3/6](https://arxiv.org/html/2505.20278v3) | Functional-equivalence substitution graph и coverage | Идея структуры support уже известна; здесь двудольные token bindings, не тот же substitution graph |
| [Pruthi et al., 2611.13498v2](https://arxiv.org/html/2611.13498v2) | Composition equivalence/module coverage | Здесь прямое связывание, не композиции функций; нельзя переносить их выводы без этой оговорки |
| [Lubana et al., A Percolation Model of Emergence, 2408.12578v2, §§4–7](https://arxiv.org/html/2408.12578v2) | Bipartite entity–property support, concept propagation (DDᵀ)ⁿD и переход связности при приобретении unseen compositions | Очень близкая предыдущая идея. У нас connected degree-matched pair, равные расстояния и explicit-context recall, а не поиск перколяционного порога. Проверены targeted methods, не выполнен replay |
| [Castellon/Biswas, CompLearn@ICML2026](https://compositional-learning.github.io/) | Biregular/Ramanujan **weight initialization masks** и curriculum generalization | Это topology весов, не support training bindings. Primary [indexed abstract](https://openreview.net/attachment?id=rVk2CBi14h&name=pdf) доступен в поиске; полный PDF blocked403. Численные claims не перенесены |

Последние две работы добавлены prospective continuation, не молчаливым
переписыванием PRIOR_ART_AUDIT. [LITERATURE.json](../experiments/EXP-003/LITERATURE.json)
фиксирует ссылки, версии, access limits и hash нового первоисточника.
Novelty status — **INCREMENTAL / world priority UNVERIFIED**, не POTENTIALLY_NEW.
Общий тезис «data graph влияет на generalization» уже имеет prior art.

## 9. Выполненные проверки и воспроизводимость

- Source freeze `d17930a`, clean worktree; metadata `git_dirty=false`.
- CLI CPU audit завершён: **3.153123421s** для audit+minimum search. Интервал
  исключает process startup, preservation check и output I/O; это не neural
  throughput benchmark. CPU в WSL reported AMD Ryzen7 170; Python3.12.13,
  NumPy2.5.4,NetworkX3.6.1, BLAS/OMP threads1. Полная metadata сохранена.
- **78 tests PASS,5 deselected,37.85s**. Исключены четыре120stepoverfit cases и
  optimizer-runner test по явному запрету пользователя на обучение. Остальные
  regression checks не ослаблялись;16новых focused tests PASS.
- Independent pre-run review PASS: exact instrument SHA, альтернативный parser,
  graph enumeration и cycle counting. [PRE_RUN_REVIEW](../experiments/EXP-003/PRE_RUN_REVIEW.json).
- Сохранены hashes **197** protected EXP-001/002/prior-art files; исходники
  моделей/checkpoints не изменены. [PROTECTED](../experiments/EXP-003/PROTECTED.json).
- Первый development pass обнаружил TypeError: positional layout совпал с metadata
  keyword. Исправлено имя аргумента, не научные gates. Сбой сохранён в
  [PREFLIGHT](../experiments/EXP-003/PREFLIGHT.json), не скрыт как успешный запуск.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 120s \
  .venv/bin/python experiments/EXP-003/graph_design.py \
  --output /tmp/exp003-design-replay
```

Путь должен быть новым. Сравнить design.json с retained artifact; SHA corpora и
целочисленные counts должны совпадать, спектры tolerance1e-10. Metadata clocks
и output path отличаются закономерно. Окончательная независимая replay/review
фиксируется отдельным [FINAL_REVIEW](../experiments/EXP-003/FINAL_REVIEW.json).

## Кратко для GPT-6

**GO_DESIGN_ONLY.** Pair A/B:5+5,3-regular,15edges, connected, VF2 noniso,
λ₂=.460655337083/.333333333333, C4=5/6, distances identical.
720examples/cycle; exact per-position/unigram/label counts and96exposures/edge.
Shared2000lookup,656common-unseen querycells,96same-query counterfactualpairs,
160seen+160unseen overwritecases;10,784baseoraclelabels +10relabelings.
Planned per arm900steps/460800tokens/28800labels, not executed.
Next: freeze an affordable baseline qualification/learning protocol and a fresh
final test, resolve timeout outside EXP-002. No neural training/push/checkpoint
change. Claim only a feasible matched support-family contrast; joint frequencies,
cycles and twins preclude an isolated spectral-mechanism claim.
