# Семейство архитектур: Delta Memory (`architectures/delta_memory/`)

## 1. Назначение в GENESIS LAB
Реализует быструю матричную ассоциативную память фиксированного размера $\Theta(H d_v d_k)$ с правилом дельта-коррекции Видроу–Хоффа и гейтом забывания (**Gated DeltaNet**, Yang, Kautz, Hatamizadeh, ICLR 2025, `arXiv:2412.06464`).

## 2. Строгое каноническое уравнение (исправленное по результатам аудита `HYPODIVE_TRIAGE.md`)
Для каждой головы $h \in \{1, \dots, H\}$ состояние памяти $S_t \in \mathbb{R}^{d_h \times d_h}$ при входном нормированном ключе $k_t \in \mathbb{R}^{d_h}$ ($\|k_t\|_2 = 1$), значении $v_t \in \mathbb{R}^{d_h}$, скалярном гейте удерживания/затухания $\alpha_t \in (0, 1)$ и шаге дельта-записи $\beta_t \in (0, 1)$ обновляется по формуле:

$$S_t = S_{t-1}\left(\alpha_t (I - \beta_t k_t k_t^\top)\right) + \beta_t v_t k_t^\top = \alpha_t S_{t-1} - \alpha_t \beta_t (S_{t-1} k_t) k_t^\top + \beta_t v_t k_t^\top$$

Чтение из памяти по запросу $q_t \in \mathbb{R}^{d_h}$:
$$y_t = S_t q_t$$

### Инвариант алгебраической корректности
Затухание $\alpha_t$ применяется **до** вычитания старого предсказания:
$$\tilde{S}_t = \alpha_t S_{t-1}, \quad S_t = \tilde{S}_t + \beta_t (v_t - \tilde{S}_t k_t) k_t^\top$$
Контрольное скалярное тождество (проверяется автоматически в `experiments/EXP-001/test_exp001_minimal.py`):
при $S_0 = 1, k_1 = 1, v_1 = 0, \alpha_1 = 0.5, \beta_1 = 0.5$ значение $S_1$ строго равно **$0.25$** (в отличие от ошибочного $0.0$ при пропуске множителя $\alpha_t$).

## 3. Реализация в репозитории
- Модульная реализация для `EXP-001`: [`src/genesis/exp001_models.py`](../../src/genesis/exp001_models.py) (`GatedDeltaNetBlock`, подерживает как канонический режим `canonical_gdn`, так и контрольные абляции `no_delta_rule` и `no_erase_gate`).
