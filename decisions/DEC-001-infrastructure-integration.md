# DEC-001: Неразрушающая интеграция RESEARCH INFRASTRUCTURE 001 и учёт аудита `HYPODIVE_TRIAGE.md`

- **Дата:** `2026-11-16`
- **Статус:** `ACCEPTED`

## Контекст
В каталоге `/home/eldos/genesis_lab` уже существовали:
1. Квалифицированный стенд `GL0` (`genesis_lab/*.py`, `configs/smoke.json`, `results/gl0_smoke/`, `tests/test_lab.py`), где `genesis_lab/analyze.py` проверяет неизменность SHA-256 хэшей файлов `genesis_lab/*.py` относительно коммита `828b3d3`.
2. Артефакты фальсификационного аудита `results/antigravity_audit_001/` и `research/HYPODIVE_TRIAGE.md`.

## Решение
1. **Запрет модификации замороженных ядер `GL0`:** файлы `genesis_lab/*.py`, `configs/smoke.json` и `results/*` сохраняются побайтово неизменными.
2. **Модульное расширение в `src/` и `experiments/EXP-001/`:** каноническая реализация `GatedDeltaNet` (с исправленной формулой $S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$) и гибрида `HybridTransformerGDN` размещена в `src/genesis/exp001_models.py` и `src/benchmarks/associative_recall.py`.
3. **Разделение статусов верификации:** в `research/sources/VERIFICATION_REGISTRY.md` и `research/literature_matrix.csv` строго разделены подтверждённые математические теоремы (`VERIFIED`), авторские замеры из статей (`AUTHOR-CLAIM`), непроверенные препринты без кода (`UNVERIFIED`) и опровергнутые трактовки (`CONTRADICTED`).
