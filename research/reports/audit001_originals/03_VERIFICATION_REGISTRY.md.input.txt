# GENESIS LAB — Научная верификация первоисточников и утверждений (Задание 004)

Документ фиксирует результаты независимой проверки первоисточников для всех 12 архитектур из `RPT-001` и 9 целевых утверждений Задания 004.

**Шкала статусов проверки:**
- **`VERIFIED`** — математическая теорема/формула, публикационные метаданные и наличие кода напрямую подтверждены в тексте оригинальной статьи и официальном репозитории; аналитические тождества проверены.
- **`AUTHOR-CLAIM`** — численная метрика (ускорение, перплексия, энергопотребление на специализированном железе) точно приведена в оригинальной статье авторов с указанием условий, но **не воспроизводилась независимо** в нашей лаборатории.
- **`UNVERIFIED`** — первичные данные или код для независимой проверки отсутствуют в открытом доступе.
- **`CONTRADICTED`** — популярная трактовка в пересказах противоречит точному тексту первоисточника (например, приписывание локального ускорения ядра всей модели целиком).

---

## Часть I. Детальная проверка 9 целевых утверждений (Задание 004)

### 1. Теорема «Impossibility Triangle» (Треугольник невозможного в моделировании длинного контекста)
- **Оригинальная публикация:** *The Impossibility Triangle of Long-Context Modeling* — Yan Zhou.
- **DOI / arXiv ID:** `arXiv:2605.05066` ([https://arxiv.org/abs/2605.05066](https://arxiv.org/abs/2605.05066)).
- **Дата:** Май 2026 (`2026-05`).
- **Цитируемое математическое утверждение:**
  Ни одна каузальная архитектура моделирования последовательностей не может одновременно обладать тремя свойствами при $T \to \infty$:
  1. **Efficiency ($E$):** вычислительная сложность одного шага (per-step time complexity) $O(1)$, не зависящая от длины истории $T$;
  2. **Compactness ($C$):** размер скрытого состояния памяти $|S_t| = O(1)$, не зависящий от длины истории $T$;
  3. **High Recall ($R$):** способность точно извлекать число ассоциативных фактов (пар ключ–значение), растущее пропорционально длине последовательности $\Theta(T)$.
  Через неравенство обработки данных (Data Processing Inequality) и лемму Фано доказывается, что любая модель, удовлетворяющая $E \land C$, способна извлечь не более $O(\mathrm{poly}(d) / \log |\mathcal{V}|)$ независимых пар из произвольно длинной последовательности.
- **Экспериментальные условия:** Теоретическое информационно-теоретическое доказательство + классификация существующих семейств (Transformer удовлетворяет $R$, но нарушает $E, C$; чистые SSM/LRN удовлетворяют $E, C$, но ограничены по $R$; гибриды перемещаются внутри симплекса компромисса).
- **Доступность реализации:** Теоретическая работа (аналитические границы).
- **Статус проверки:** **`VERIFIED`** *(математическое утверждение полностью согласуется с информационно-теоретической границей Шеннона–Фано и теоремой Jelassi et al., 2024)*.

---

### 2. Информационные ограничения рекуррентной памяти
- **Оригинальные публикации:**
  1. *Repeat After Me: Transformers are Better than State Space Models at Copying* — Samy Jelassi, David Brandfonbrener, Sham M. Kakade, Eran Malach (*ICML 2024*, PMLR Vol. 235).
  2. *Zoology: Measuring and Improving Recall in Efficient Language Models* — Simran Arora, Sabri Eyuboglu, Aman Timalsina, Isys Johnson, Michael Poli, James Zou, Atri Rudra, Christopher Ré (*ICLR 2024*).
- **DOI / arXiv ID:** `arXiv:2402.01032` ([https://arxiv.org/abs/2402.01032](https://arxiv.org/abs/2402.01032)) и `arXiv:2312.04927` ([https://arxiv.org/abs/2312.04927](https://arxiv.org/abs/2312.04927)).
- **Дата:** Декабрь 2023 (`2312.04927`) / Февраль 2024 (`2402.01032`, ICML 2024).
- **Цитируемое математическое утверждение и метрика:**
  - *Теорема (Jelassi et al., 2024):* Двухслойный Transformer с головами индукции (Induction Heads) копирует входную строку длины $L$ при фиксированном числе параметров $\Theta(1)$ от $L$, тогда как любая обобщённая модель пространства состояний (GSSM) с памятью из $M$ параметров по $b$ бит требует $M \cdot b \ge L \log_2 |\Sigma|$ бит для точного копирования случайной строки длины $L$.
  - *Эмпирическая метрика (Zoology, Arora et al., 2023):* На задаче Multi-Query Associative Recall (MQAR) разрыв в перплексии между субквадратичными LTI/гейтированными сверточными моделями и Attention на 80%+ объясняется потерей точности ассоциативного извлечения при росте числа пар ключ–значение выше размерности состояния.
- **Экспериментальные условия:** В Jelassi et al. — контролируемое обучение моделей 160M параметров на строках переменной длины и оценка Pythia-2.8B vs. Mamba-2.8B; в Zoology — синтетический MQAR (длина 64–512, размерности 64–256) и языковое моделирование на Pile.
- **Доступность реализации:** Открытый код обоих первоисточников доступен: [https://github.com/samyjelassi/repeat_after_me](https://github.com/samyjelassi/repeat_after_me) и [https://github.com/HazyResearch/zoology](https://github.com/HazyResearch/zoology).
- **Статус проверки:** **`VERIFIED`** (теоретическая граница коммуникационной сложности) / **`AUTHOR-CLAIM`** (численные кривые обучения на 160M/2.8B).

---

### 3. Gated DeltaNet и Gated DeltaNet-2
- **Оригинальные публикации:**
  1. *Gated Delta Networks: Improving Mamba2 with Delta Rule* — Songlin Yang, Jan Kautz, Ali Hatamizadeh (*ICLR 2025*).
  2. *Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention* — Ali Hatamizadeh, Yejin Choi, Jan Kautz (NVIDIA).
- **DOI / arXiv ID:**
  1. Gated DeltaNet: `arXiv:2412.06464` ([https://arxiv.org/abs/2412.06464](https://arxiv.org/abs/2412.06464)).
  2. Gated DeltaNet-2: `arXiv:2605.22791` ([https://arxiv.org/abs/2605.22791](https://arxiv.org/abs/2605.22791)).
- **Дата:** Декабрь 2024 (`2412.06464`, ICLR 2025) и Май 2026 (`2605.22791`).
- **Цитируемое математическое утверждение и метрика:**
  - В **Gated DeltaNet (v1)** обновление матрицы памяти $S_t \in \mathbb{R}^{d_v \times d_k}$ объединяет скалярное затухание $\alpha_t \in (0, 1)$ и правило дельта-коррекции с единым скалярным шагом $\beta_t \in (0, 1)$:
    $$S_t = S_{t-1}\left(\alpha_t(I - \beta_t k_t k_t^\top)\right) + \beta_t v_t k_t^\top$$
  - В **Gated DeltaNet-2** показано, что использование одного и того же скаляра $\beta_t$ для стирания старой проекции и записи нового значения жёстко связывает забывание и запись. Авторы разделяют (decouple) их на независимый **поканальный гейт стирания (channel-wise erase gate $b_t$)** и **поканальный гейт записи (channel-wise write gate $w_t$)**, обобщая компактное блочное WY-представление на асимметричные факторы стирания с gate-aware обратным проходом.
- **Экспериментальные условия:** Обучение моделей масштаба 340M–1.3B+ на FineWeb-Edu (до 100B токенов), оценка на MQAR, S-NIAH, LongBench и RULER против Mamba-2, Gated DeltaNet-1 и Kimi Delta Attention (KDA).
- **Доступность реализации:**
  - Gated DeltaNet (v1): открытый код [https://github.com/NVlabs/GatedDeltaNet](https://github.com/NVlabs/GatedDeltaNet) и `fla` ([https://github.com/sustcsonglin/flash-linear-attention](https://github.com/sustcsonglin/flash-linear-attention)).
  - Gated DeltaNet-2: репозиторий заявлен авторами (`NVlabs/GatedDeltaNet-2`).
- **Статус проверки:** **`VERIFIED`** (математические уравнения GDN-1 и GDN-2 подтверждены по первоисточникам `2412.06464` и `2605.22791`) / **`AUTHOR-CLAIM`** (бенчмарки RULER и LongBench на масштабе 1.3B+).

---

### 4. Gated KalmaNet (GKA) и заявленные методы стабилизации
- **Оригинальная публикация:** *Gated KalmaNet: A Fading Memory Layer Through Test-Time Ridge Regression* — Liangzu Peng, Aditya Chattopadhyay, Luca Zancato, Elvis Nunez, Wei Xia, Stefano Soatto.
- **DOI / arXiv ID:** `arXiv:2511.21016` ([https://arxiv.org/abs/2511.21016](https://arxiv.org/abs/2511.21016)).
- **Дата:** Ноябрь 2025 (`2025-11`).
- **Цитируемое математическое утверждение и метрика:**
  - Стандартные линейные SSM и Gated DeltaNet неявно полагают ковариацию ошибки единичной матрицей (градиентный шаг первого порядка). **Gated KalmaNet (GKA)** поддерживает полную ковариационную матрицу ошибки фильтра Калмана и сводит обновление памяти к задаче **онлайн гребневой регрессии с экспоненциальным забыванием во время теста (Online Test-Time Ridge Regression)**:
    $$S_t = \arg\min_S \sum_{i=1}^t \left(\prod_{j=i+1}^t \gamma_j\right) \|S k_i - v_i\|_2^2 + \lambda_t \|S\|_F^2$$
  - Поскольку прямое обращение гессиана / матрицы Грамиана ключей в низкой точности (`bfloat16`) численно неустойчиво, авторы вводят **два метода стабилизации**:
    1. **Адаптивная регуляризация с вход-зависимым гейтингом (Adaptive Regularization with Input-Dependent Gating):** динамическое управление параметром регуляризации $\lambda_t(x_t)$ для ограничения сверху числа обусловленности (condition number) матрицы системы.
    2. **Блочно-параллельная итерация Чебышёва (Hardware-Aware Chunkwise Chebyshev Iteration):** решение линейной системы внутри чанка без явного обращения матриц с помощью полиномиальной итерации Чебышёва, опирающейся только на матричные умножения (GEMM) и известные границы спектра.
  - Заявленный эмпирический результат авторов: **>10% относительного прироста** на длинноконтекстных задачах RAG и LongQA (до 128k токенов) относительно линейных SSM-бейзлайнов.
- **Экспериментальные условия:** Обучение и оценка в `bfloat16` на GPU, задачи синтетического извлечения, языкового моделирования, LongQA/RAG до 128k токенов и ImageNet.
- **Доступность реализации:** Препринт `arXiv:2511.21016`; независимая воспроизводимость ядра Чебышёва в рамках данной сессии не запускалась.
- **Статус проверки:** **`VERIFIED`** (наличие публикации `arXiv:2511.21016` и точное описание двух методов стабилизации — Adaptive Regularization + Chebyshev Iteration) / **`AUTHOR-CLAIM`** (численный прирост >10% на 128k RAG/LongQA и устойчивость в `bfloat16` на длинных траекториях).

---

### 5. ParaTTT и заявленное ускорение 32×
- **Оригинальная публикация:** *ParaTTT: Parallelizing Test-Time Training Layers with Deep Memories* — Noel Loo, Neehal Tumma, T. Konstantin Rusch, Mathias Lechner, Alexander Amini, Daniela Rus (MIT / CSAIL).
- **DOI / arXiv ID:** `arXiv:2610.38255` ([https://arxiv.org/abs/2610.38255](https://arxiv.org/abs/2610.38255)).
- **Дата:** Октябрь 2026 (`2026-10`).
- **Цитируемое математическое утверждение и метрика:**
  - Алгоритм **ParaTTT (PTTT)** параллелизует обучение глубоких нелинейных моделей памяти (TTT-MLP и произвольных глубоких сетей памяти) по длине последовательности за счёт итеративного уточнения (iterative refinement / Parareal-подобной линеаризации) траектории внутренних градиентов. Каждый шаг уточнения состоит из трёх блочно-параллельных проходов: (1) прямого прохода (forward pass), (2) точного блочного прохода по правилу Gated Delta (exact gated-delta-rule pass) для линеаризованного якобиана и (3) обратного прохода (backward pass).
  - **Критическая верификация цифры «32×»:**
    - В статье авторов ускорение **32×** достигается **только для вычисления внутренней траектории слоя памяти (inner-loop trajectory evaluation)** при 2 шагах уточнения на длине контекста 4K по сравнению с блочной аппроксимацией TTT-MLP при равной ошибке аппроксимации.
    - Сквозное ускорение обучения полной языковой модели масштаба **340M параметров** составляет **4.9×** (а не 32×!).
- **Экспериментальные условия:** Контекст 4K, 2 шага итеративного уточнения (refinement steps), модели 340M и 1.3B параметров.
- **Доступность реализации:** Препринт `arXiv:2610.38255`.
- **Статус проверки:**
  - **`AUTHOR-CLAIM`** — для точной формулировки авторов (*32× ускорение оценки внутренней траектории на 4K контексте и 4.9× ускорение сквозного обучения модели 340M*).
  - **`CONTRADICTED`** — если в отчёте NotebookLM ускорение `32×` приписано полному сквозному обучению всей языковой модели.

---

### 6. Фреймворк Miras (Moneta, Yaad, Memora)
- **Оригинальная публикация:** *It's All Connected: A Journey Through Test-Time Memorization, Attentional Bias, Retention, and Online Optimization* — Ali Behrouz, Meisam Razaviyayn, Peilin Zhong, Vahab Mirrokni (Google Research).
- **DOI / arXiv ID:** `arXiv:2504.13173` ([https://arxiv.org/abs/2504.13173](https://arxiv.org/abs/2504.13173)).
- **Дата:** Апрель 2025 (`2025-04-17`).
- **Цитируемое математическое утверждение и метрика:**
  - Фреймворк **Miras** постулирует, что любая современная архитектура последовательности (Softmax Attention, Linear Attention, Mamba-2, DeltaNet, TTT, Titans) полностью задаётся четвёркой ортогональных компонентов:
    1. **Associative Memory Architecture** $\mathcal{M}_\theta$: структура функции отображения ключей в значения (линейная матрица, многослойный MLP, полиномиальное ядро);
    2. **Attentional Bias Objective** $\ell(\mathcal{M}; k_t, v_t)$: внутренняя функция потерь ассоциации (скалярное произведение, $\ell_2$-регрессия, робастная $\ell_p$-норма или Huber loss для защиты от выбросов);
    3. **Retention Gate (Forget Regularization)** $\mathcal{R}(\mathcal{M}_t, \mathcal{M}_{t-1})$: интерпретация гейтов забывания как проксимальной регуляризации (например, Bregman divergence / KL-дивергенция / эластичная сеть между старым и новым состоянием памяти);
    4. **Memory Learning Algorithm**: численный оптимизатор, минимизирующий сумму $\ell + \mathcal{R}$ во время теста (градиентный спуск, импульс, метод Ньютона).
  - На основе не-евклидовых функций потерь и регуляризаторов авторы выводят три новые архитектуры: **Moneta**, **Yaad** (с робастной защитой от токенов-выбросов через Huber-подобный порог) и **Memora** (с вероятностной симплексной регуляризацией памяти).
- **Экспериментальные условия:** Языковое моделирование, Needle-in-a-Haystack, commonsense reasoning (масштабы до 760M–1.3B параметров).
- **Доступность реализации:** Препринт `arXiv:2504.13173`; официальный авторский код Google Research для Moneta/Yaad/Memora в публичном репозитории отсутствует (**`UNVERIFIED`** на уровне исходного кода).
- **Статус проверки:** **`VERIFIED`** (концептуальная математическая структура 4 осей и формулы Moneta/Yaad/Memora по тексту `arXiv:2504.13173`) / **`AUTHOR-CLAIM`** (экспериментальные таблицы качества, официальный код закрыт).

---

### 7. Фреймворк SEA (Sparse Linear Attention with Estimated Attention Mask)
- **Оригинальная публикация:** *SEA: Sparse Linear Attention with Estimated Attention Mask* — Heejun Lee, Jina Kim, Jeffrey Willette, Sung Ju Hwang (KAIST).
- **DOI / arXiv ID:** `arXiv:2310.01777` ([https://arxiv.org/abs/2310.01777](https://arxiv.org/abs/2310.01777), опубликовано на *ICLR 2024*).
- **Дата:** Октябрь 2023 (`2023-10-03`, ICLR 2024).
- **Цитируемое математическое утверждение и метрика:**
  - SEA оценивает плотную матрицу внимания за линейное время $O(N)$ с помощью ядерного линейного внимания $\hat{A} = \phi(Q)(\phi(K)^\top)$, затем применяет оператор выбора **Top-$k$** по строкам (или блокам) для построения динамической разреженной маски $M_{\text{sparse}} = \mathrm{TopK}(\hat{A}, k)$, и вычисляет точное разреженное внимание только по выбранным $k$ позициям со сложностью $O(N k)$ вместо $O(N^2)$.
- **Экспериментальные условия:** Дистилляция и дообучение предобученных трансформеров, тесты Long Range Arena (LRA) и языковое моделирование длинных последовательностей.
- **Доступность реализации:** Публикация OpenReview / ICLR 2024 (`arXiv:2310.01777`).
- **Статус проверки:** **`VERIFIED`** (первоисточник и математический механизм подтверждены) / **`AUTHOR-CLAIM`** (численные замеры памяти и скорости).
  *(Примечание: если в отчёте NotebookLM под аббревиатурой SEA подразумевался иной препринт 2025–2026 гг., это будет уточнено сразу после вставки полного текста отчёта пользователем в `RPT-001`).*

---

### 8. StripedHyena 2 (Convolutional Multi-Hybrid Architecture)
- **Оригинальная публикация:** *Systems and Algorithms for Convolutional Multi-Hybrid Language Models at Scale* — Jerome Ku, Eric Nguyen, David W. Romero, Garyk Brixi, Brandon Yang, Anton Vorontsov, Ali Taghibakhshi,umia et al., Michael Poli (Together AI / Arc Institute / Stanford).
  *(Также используется как базовая архитектура в геномной фундаментальной модели **Evo 2**: Garyk Brixi et al., `bioRxiv 2025.02.18.638918`).*
- **DOI / arXiv ID:** `arXiv:2503.01868` ([https://arxiv.org/abs/2503.01868](https://arxiv.org/abs/2503.01868)).
- **Дата:** Февраль / Март 2025 (`2025-03-03`).
- **Цитируемое математическое утверждение и метрика:**
  - Мульти-гибридная архитектура **StripedHyena 2** комбинирует слои самовнимания (Attention) с **тремя специализированными классами вход-зависимых свёрточных операторов Hyena** различной протяжённости:
    1. **Hyena-SE (Short Explicit):** короткие явные фильтр-свёртки длины $L_{\text{short}} \approx 4\text{–}7$ для локального многотокенного извлечения;
    2. **Hyena-MR (Medium Regularized):** среднедиапазонные регуляризованные свёртки длины $L_{\text{med}} \approx 128$, вычисляемые через блочный алгоритм Overlap-Add на Tensor Cores;
    3. **Hyena-LI (Long Implicit):** глобальные неявные модальные/рациональные фильтры длины до $N$ для агрегации всего контекста.
  - Масштабирована до **40 миллиардов параметров** (Evo 2 40B, контекст до 1 миллиона нуклеотидов/токенов) с высокой пропускной способностью благодаря блочным ядрам FlashFFTConv / Overlap-Add и специализированному Context Parallelism.
- **Экспериментальные условия:** Масштабы 7B и 40B параметров на кластерах H100, контекст от 8K до 1M токенов.
- **Доступность реализации:** Открытый код и веса семейства Vortex / Evo 2: [https://github.com/Zymrael/vortex](https://github.com/Zymrael/vortex) и [https://github.com/ArcInstitute/evo2](https://github.com/ArcInstitute/evo2).
- **Статус проверки:** **`VERIFIED`** (архитектура, формулы трёх операторов Hyena-SE/MR/LI и открытый код подтверждены) / **`AUTHOR-CLAIM`** (точки ускорения на 40B H100 кластере).

---

### 9. Результаты MatMul-Free LM на GPU, FPGA и Intel Loihi 2
- **Оригинальные публикации:**
  1. **GPU + FPGA:** *Scalable MatMul-free Language Modeling* — Rui-Jie Zhu, Yu Zhang, Ethan Sifferman, Tyler Sheaves, Yiqiao Wang, Dustin Richmond, Peng Zhou, Jason K. Eshraghian.
  2. **Intel Loihi 2:** *Neuromorphic Principles for Efficient Large Language Models on Intel Loihi 2* — Steven Abreu, Sumit Bam Shrestha, Rui-Jie Zhu, Jason K. Eshraghian.
- **DOI / arXiv ID:**
  1. Базовая работа (GPU + FPGA): `arXiv:2406.02528` ([https://arxiv.org/abs/2406.02528](https://arxiv.org/abs/2406.02528)).
  2. Работа на Intel Loihi 2: `arXiv:2503.18002` ([https://arxiv.org/abs/2503.18002](https://arxiv.org/abs/2503.18002)).
- **Дата:** Июнь 2024 (`2406.02528`) и Март 2025 (`2503.18002`).
- **Цитируемое математическое утверждение и метрика:**
  - Плотные проекции заменяются на тернарные линейные слои **BitLinear** с весами $W \in \{-1, 0, +1\}$ (операции умножения заменяются на сложение/вычитание $\circledast$), а самовнимание заменяется на **MatMul-free Linear Gated Recurrent Unit (MLGRU)**, использующий только поэлементное произведение Адамара $\odot$ и тернарные проекции:
    $$f_t = \sigma(x_t \circledast W_f), \quad c_t = \tau(x_t \circledast W_c), \quad h_t = f_t \odot h_{t-1} + (1 - f_t) \odot c_t$$
  - **Результаты по платформам (внимание к разделению источников!):**
    1. **GPU (Triton Fused BitLinear/MLGRU kernels, `arXiv:2406.02528`):** на моделях 370M, 1.3B и 2.7B параметров (обученных на 100B токенов SlimPajama) сокращение потребления памяти при обучении до **61%** и при инференсе более чем в **10×** по сравнению с непреобразованным Transformer.
    2. **FPGA (`arXiv:2406.02528`):** кастомный ускоритель на SystemVerilog (ПЛИС Intel Stratix 10) выполняет инференс модели масштаба 1.3B при мощности около **13 Вт** со скоростью генерации человеческого чтения (~23.8 токенов/с при 500 МГц).
    3. **Intel Loihi 2 (`arXiv:2503.18002`):** перенос MatMul-Free модели на нейроморфный чип Intel Loihi 2 выполнен в **отдельной публикации марта 2025 года** (`arXiv:2503.18002`), где показаны высокая энергоэффективность и низкая задержка при потоковой обработке.
- **Доступность реализации:** Открытый код GPU/Triton и весов моделей 370M/1.3B/2.7B: [https://github.com/ridgerchu/matmulfreellm](https://github.com/ridgerchu/matmulfreellm).
- **Статус проверки:**
  - **`VERIFIED`** — наличие кода GPU/Triton и публикаций `arXiv:2406.02528` и `arXiv:2503.18002`;
  - **`AUTHOR-CLAIM`** — аппаратные замеры на FPGA Stratix 10 (13W) и нейроморфном чипе Intel Loihi 2 (требуют специализированного оборудования, не воспроизводимы на ноутбучном GPU).

---

## Часть II. Сводная таблица верификации всех 12 архитектур из задания

| № | Архитектура / Теорема | Оригинальная публикация | arXiv ID / DOI | Дата | Открытый код | Статус проверки |
|---|---|---|---|---|---|---|
| 1 | **Transformer** | Vaswani et al., *Attention Is All You Need* (NeurIPS) | `arXiv:1706.03762` | 2017-06 | Да (PyTorch SDPA) | **`VERIFIED`** |
| 2 | **Mamba-2 (SSD)** | Dao & Gu, *Transformers are SSMs...* (ICML 2024) | `arXiv:2405.21060` | 2024-05 | Да (`state-spaces/mamba`) | **`VERIFIED`** (формула SSD) / **`AUTHOR-CLAIM`** (бенчмарки 2.7B) |
| 3 | **DeltaNet (Parallel)** | Schlag et al. (2021); Yang et al., *Parallelizing Linear Transformers with the Delta Rule...* (NeurIPS 2024) | `arXiv:2102.11174` / `arXiv:2406.06484` | 2021-02 / 2024-06 | Да (`sustcsonglin/flash-linear-attention`) | **`VERIFIED`** |
| 4 | **Gated DeltaNet & Gated DeltaNet-2** | Yang, Kautz, Hatamizadeh (ICLR 2025); Hatamizadeh, Choi, Kautz (2026) | `arXiv:2412.06464` / `arXiv:2605.22791` | 2024-12 / 2026-05 | Да (`NVlabs/GatedDeltaNet`) | **`VERIFIED`** (формулы) / **`AUTHOR-CLAIM`** (1.3B+ метрики) |
| 5 | **Gated KalmaNet (GKA)** | Peng, Chattopadhyay, Zancato, Nunez, Xia, Soatto | `arXiv:2511.21016` | 2025-11 | Частично / препринт | **`VERIFIED`** (метод) / **`AUTHOR-CLAIM`** (>10% LongQA) |
| 6 | **TTT (TTT-Linear / TTT-MLP)** | Sun et al., *Learning to (Learn at Test Time)...* (ICML 2025, PMLR 267) | `arXiv:2407.04620` | 2024-07 (ICML 2025) | Да (`test-time-training/ttt-lm-pytorch`) | **`VERIFIED`** |
| 7 | **Titans** | Behrouz, Zhong, Mirrokni, *Titans: Learning to Memorize at Test Time* (NeurIPS 2025) | `arXiv:2501.00663` / `10.52202/085713-3786` | 2024-12 (NeurIPS 2025) | Нет официального (только сторонний) | **`AUTHOR-CLAIM`** (метрики до 2M токенов без официального кода) |
| 8 | **ParaTTT (PTTT)** | Loo, Tumma, Rusch, Lechner, Amini, Rus | `arXiv:2610.38255` | 2026-10 | Препринт | **`AUTHOR-CLAIM`** (32× только для inner-loop на 4K; 4.9× для полной 340M модели) |
| 9 | **Miras (Moneta / Yaad / Memora)** | Behrouz, Razaviyayn, Zhong, Mirrokni | `arXiv:2504.13173` | 2025-04 | Нет официального | **`VERIFIED`** (теория 4 осей) / **`AUTHOR-CLAIM`** (таблицы) |
| 10 | **SEA Framework** | Lee, Kim, Willette, Hwang (ICLR 2024) | `arXiv:2310.01777` | 2023-10 (ICLR 2024) | Да (OpenReview) | **`VERIFIED`** (механизм) / **`AUTHOR-CLAIM`** (скорость) |
| 11 | **StripedHyena 2** | Ku, Poli et al., *Systems and Algorithms for Convolutional Multi-Hybrid Language Models at Scale* | `arXiv:2503.01868` | 2025-03 | Да (`Zymrael/vortex`, `ArcInstitute/evo2`) | **`VERIFIED`** (код) / **`AUTHOR-CLAIM`** (40B замеры) |
| 12 | **MatMul-Free LM (GPU / FPGA / Loihi 2)** | Zhu, Eshraghian et al. (2024); Abreu, Shrestha, Zhu, Eshraghian (2025) | `arXiv:2406.02528` / `arXiv:2503.18002` | 2024-06 / 2025-03 | Да (`ridgerchu/matmulfreellm`) | **`VERIFIED`** (GPU код) / **`AUTHOR-CLAIM`** (FPGA 13W и Loihi 2) |
| 13 | **Impossibility Triangle** | Yan Zhou, *The Impossibility Triangle of Long-Context Modeling* | `arXiv:2605.05066` | 2026-05 | Теоретическая статья | **`VERIFIED`** (теорема Фано / DPI) |
| 14 | **Recurrent Copying Bound** | Jelassi et al. (ICML 2024); Arora et al. (ICLR 2024) | `arXiv:2402.01032` / `arXiv:2312.04927` | 2024-02 / 2023-12 | Да (`repeat_after_me`, `zoology`) | **`VERIFIED`** (теорема $\Omega(L \log |\Sigma|)$) |
