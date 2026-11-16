# Семейство архитектур: Transformer (`architectures/transformer/`)

## 1. Назначение в GENESIS LAB
Служит верхним эталоном точности ассоциативного извлечения (Upper-Bound Recall Reference) при неограниченном (линейно растущем с длиной последовательности $N$) размере состояния KV-кэша $\Theta(N d)$.

## 2. Математическая спецификация
Для входной последовательности $X \in \mathbb{R}^{B \times N \times d}$ и проекций $Q, K, V \in \mathbb{R}^{B \times H \times N \times d_h}$ ($d = H \cdot d_h$):
$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_h}} + M_{\text{causal}}\right)V$$
где $(M_{\text{causal}})_{t, s} = 0$ при $s \le t$ и $-\infty$ при $s > t$ (для локального внимания с окном $W$ дополнительно требуется $t - s < W$).

## 3. Реализации в репозитории
- Базовая референсная реализация `GL0`: [`genesis_lab/models.py`](../../genesis_lab/models.py) (`AttentionBlock`, заморожена для совместимости с `GL0_RESULT.md`).
- Модульная реализация для `EXP-001`: [`src/genesis/exp001_models.py`](../../src/genesis/exp001_models.py) (`CausalTransformerBlock` / `CausalTransformerModel`).
