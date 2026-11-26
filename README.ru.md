# GENESIS

**Научно-исследовательский проект по архитектурам нейронных сетей и квалификации фундаментальных моделей на принципах фальсифицируемости и воспроизводимости.**

> **Фактический научный статус (2026-11-26):** GENESIS находится на раннем этапе инженерной и системной квалификации. **Обученная фундаментальная модель отсутствует, качество языкового моделирования не установлено, архитектурное превосходство не доказано.** Полномодельный gate (**Foundation Model Gate004**) имеет статус **`GO_DESIGN_ONLY` / `NO-GO_PRE_RUN`** без разрешения на GPU-запуск. Квалификация примитива (`OVERALL_PRIMITIVE_GATE = GO`) действует исключительно в замороженных границах малого оператора (`B=1, T=64, H=2, K=V=32`) и **не означает** готовность полной модели.

*Английская каноническая версия: [`README.md`](README.md) · Прежний README от 2026-11-17 сохранён побайтово в [`docs/audit/LEGACY_README_2026-11-17.md`](docs/audit/LEGACY_README_2026-11-17.md).*

---

## 1. Обзор и научная цель

GENESIS стартовал 2026-11-16 как компактный стенд проверки ассоциативной памяти (`GL0`), а 2026-11-17–19 перешёл к разработке воспроизводимой технологии сильного ИИ ([`research/FOUNDATION_DECISION.md`](research/FOUNDATION_DECISION.md), [`research/GENESIS_STRATEGIC_DIRECTION_001.md`](research/GENESIS_STRATEGIC_DIRECTION_001.md)). Критерий успеха — измеренная способность, надёжность и качество на единицу вычислений, а не число новых модулей.

Текущий этап — **Gate G1 (Systems)**: инженерная, численная и ресурсная квалификация кандидата **B** (`3 Gated DeltaNet : 1 Global GQA`, плотный SwiGLU) против обязательного baseline **A** (`Dense GQA Transformer`) на локальной GPU (`RTX 4050 Laptop, 6141 MiB, SM89`) до начала какого-либо предобучения на тексте.

## 2. Методология

Проект придерживается принципов **Falsification First, Reproducibility First, Evidence Before Claims** ([`.agents/RESEARCH_RULES.md`](.agents/RESEARCH_RULES.md)):

- Каждая гипотеза формулируется с явным условием опровержения и пререгистрируется до запуска.
- Отрицательные, нулевые и частичные результаты сохраняются полностью и неизменно.
- Запрещено ослаблять пороги после наблюдения ошибок и смешивать уровни доказательств (успех малого ядра ≠ успех полной модели; CPU mock ≠ GPU-производительность).
- Любой GPU-запуск требует отдельного одноразового разрешения владельца с привязкой к точному Git-коммиту и SHA256 манифеста.

## 3. Архитектуры и поколения реализаций

Подробная карта и границы поколений: [`architectures/GENESIS_FOUNDATION_SPEC.md`](architectures/GENESIS_FOUNDATION_SPEC.md) и [`docs/architecture/REPOSITORY_MAP.md`](docs/architecture/REPOSITORY_MAP.md).

- **Model A (обязательный baseline, 69,744,640 параметров на Scale S):** Dense GQA Transformer (`d=512, L=12, H=8, H_kv=2, h=64`, SwiGLU `1536`, `V=32768`, RoPE `θ=10000`, Q/K RMSNorm).
- **Model B (целевой гибрид, 68,693,584 параметров на Scale S):** 12 блоков `[GDN, GDN, GDN, Global GQA] × 3`, плотный SwiGLU `1152`; key-by-value GDN с расширением отрицательных собственных значений `β_t = 2·sigmoid(b_t)` и FP32-состоянием.
- **Model C (MoE):** отложен до доказательства узкого места плотного FFN.
- Прежние поколения (`GL0` в `genesis_lab/models.py`, черновик `EXP-001` в `src/genesis/exp001_models.py`, MQAR 1.1M в `src/genesis/memory_models.py`) сохранены раздельно для воспроизводимости.

## 4. Фактический исследовательский статус (2026-11-26)

- **`GL0` / `EXP-001` / `EXP-002` / `EXP-003`:** стенды квалифицированы; преимущество гибрида не установлено; Transformer в `EXP-002` выучил узкое извлечение (`256/256`), но провалил перенос на невиданные связки (`0/78`) и перезапись (`17/64`); эффект топологии в `EXP-003` неопределён (`INCONCLUSIVE`).
- **`FOUNDATION-FP32-BACKWARD-005` и `FOUNDATION-BF16-001`:** малый GDN-примитив (`B1/T64/H2/K=V32/chunk64`) прошёл квалификацию на RTX 4050 (`OVERALL_PRIMITIVE_GATE = GO` только в этих границах; повторный запуск запрещён).
- **`FOUNDATION-MODEL-GATE004`:** **`GO_DESIGN_ONLY` / `NO-GO_PRE_RUN`**. На CPU для полной Model B зафиксировано расхождение FP32 full-vs-token (`36` элементов вне `atol=2e-5/rtol=2e-4`, `maxabs 3.755e-5`), ошибки BF16 (`0.08744` по логитам и `0.34456` по градиенту `b`) превышают черновые цели, а число JIT-компиляций для `H8/K64/V64` не ограничено. Подробности: [`docs/research/FOUNDATION_GATE004_BLOCKERS.md`](docs/research/FOUNDATION_GATE004_BLOCKERS.md).
- **`FOUNDATION-MODEL-PRECISION-UPSTREAM-001` (`f332d74`):** активная CPU-диагностика (пререгистрирована; незакоммиченные предварительные артефакты не прошли ревизию — задача `GEN-003`).

## 5. Безопасный CPU-quickstart и онбординг AI-агентов

```bash
# Компактный контекст проекта для нового агента (только чтение)
python3 tools/agent_context.py

# Проверка структуры, ссылок, реестров, SHA256-манифестов и отсутствия секретов
python3 tools/verify_project_context.py

# Безопасный набор CPU-тестов (109 выбранных проверок без GPU/обучения)
CUDA_VISIBLE_DEVICES='' .venv/bin/python tools/run_cpu_ci.py
```

Порядок чтения для нового агента: [`AGENTS.md`](AGENTS.md) → [`.agents/CURRENT_STATE.md`](.agents/CURRENT_STATE.md) → [`.agents/HANDOFF.md`](.agents/HANDOFF.md) → [`.agents/TASKS.md`](.agents/TASKS.md) → [`docs/onboarding/AI_AGENT_ONBOARDING.md`](docs/onboarding/AI_AGENT_ONBOARDING.md).

## 6. Лицензирование

**Публичная лицензия для проекта GENESIS пока не выбрана.** Все права сохраняются за владельцем репозитория (`EldosZhupanov`) до отдельного решения владельца (`GEN-009`).
