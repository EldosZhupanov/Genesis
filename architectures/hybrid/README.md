# Семейство архитектур: Hybrid (`architectures/hybrid/`)

## 1. Назначение в GENESIS LAB
Исследует комбинацию точного локального каузального самовнимания (Local Causal Self-Attention с окном $W$) и быстрой матричной дельта-памяти (**Gated DeltaNet**) для преодоления информационного узкого горлышка чистых рекуррентных сетей при сохранении ограниченного размера состояния инференса.

## 2. Устройство гибридного блока `HybridTransformerGDNBlock` (`EXP-001`)
В каждом гибридном блоке вход $x \in \mathbb{R}^{B \times T \times d}$ проходит через:
1. **Ветвь локального каузального внимания** $a_t = \mathrm{LocalCausalAttention}(x_{\le t}, W)$;
2. **Ветвь канонического Gated DeltaNet** $m_t = \mathrm{GatedDeltaNet}(x_{\le t})$;
3. **Обучаемый покомпонентный смеситель (Feature Gate)** $g_t = \sigma(W_g [a_t; m_t] + b_g)$:
   $$u_t = \mathrm{LayerNorm}(g_t \odot a_t + (1 - g_t) \odot m_t), \quad y_t = u_t + \mathrm{FFN}(\mathrm{LayerNorm}(u_t))$$

> **Инженерное примечание о честном учёте ресурсов:**
> В референсной реализации на PyTorch обе ветви ($a_t$ и $m_t$) вычисляются явно, поэтому гейт $g_t$ управляет информационным потоком и градиентами, но **не пропускает вычисления (does not skip FLOPs)**. Все контрольные абляции (`full_hybrid`, `attn_only`, `gdn_only`, `fixed_half`, `no_delta_rule`) встроены непосредственно в класс модели для раздельного обучения и проверки.

## 3. Реализации в репозитории
- Референс `GL0` (Local Attention + GRU): [`genesis_lab/models.py`](../../genesis_lab/models.py) (`HGMBlock`).
- Модульная реализация `EXP-001` (Local Causal Transformer + Canonical Gated DeltaNet): [`src/genesis/exp001_models.py`](../../src/genesis/exp001_models.py) (`HybridTransformerGDNBlock`).
