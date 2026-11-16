# Семейство архитектур: Recurrent (`architectures/recurrent/`)

## 1. Назначение в GENESIS LAB
Служит контрольным векторным рекуррентным бейзлайном (`GRU` и диагональный `SelectiveSSM`), сжимающим историю последовательности в векторное состояние $\Theta(d)$ на каждый слой.

## 2. Математическая спецификация (`GRU`)
$$z_t = \sigma(W_z x_t + U_z h_{t-1} + b_z), \quad r_t = \sigma(W_r x_t + U_r h_{t-1} + b_r)$$
$$\tilde{h}_t = \tanh(W_h x_t + U_h (r_t \odot h_{t-1}) + b_h), \quad h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$$

## 3. Реализации в репозитории
- Базовая референсная реализация `GL0`: [`genesis_lab/models.py`](../../genesis_lab/models.py) (`GRUBlock`, `SelectiveSSMBlock`).
- Модульная реализация для `EXP-001`: [`src/genesis/exp001_models.py`](../../src/genesis/exp001_models.py) (`GRURecurrentBlock`).
