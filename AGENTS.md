# GENESIS LAB workflow

Read NOW.md, git status and the active research protocol first. Keep one canonical
implementation in genesis_lab. Do not overwrite run directories, frozen configs,
protocols or failures. A later correction gets its own record and run ID.

Scientific claims need independently recomputed labels/metrics, data/source hashes,
matched task semantics and explicit budgets. Seed repetition is not independent
corpus replication. Distinguish parameter matching, data matching and compute
matching. Never call SelectiveSSM Mamba-2 or a dense mask a sparse kernel.

Run .venv/bin/python -m pytest -q and git diff --check for code changes. Use an
independent read-only reviewer before a research run and before final handoff.
Do not add Rust, CUDA kernels or database services without a measured constraint.
No training or external scheduled work outside the user's authorized bounded task.


## Обязательные инженерные правила (GENESIS LAB — RESEARCH INFRASTRUCTURE 001)

1. Каждый эксперимент получает уникальный ID (например, `GL0`, `EXP-001`, `EXP-002`).
2. Каждая гипотеза должна быть опровержимой (фальсифицируемой, с явным условием отказа).
3. Каждый результат содержит конфигурацию, seed, версию кода (Git SHA + SHA-256 хэши исходников) и спецификацию оборудования.
4. Отрицательные и нулевые результаты сохраняются в полном объёме наравне с положительными.
5. Исходные данные и замороженные артефакты не изменяются без сохранения происхождения (provenance) и версий.
6. Агент не объявляет научный прорыв или превосходство архитектуры без независимого воспроизводимого подтверждения.
7. Исследовательский агент не оценивает собственные улучшения исключительно собственными критериями (обязательны независимый оракул разметки и внешняя/независимая ревизия).
8. Запрещены непроверенные автономные изменения производственной и базовой исследовательской инфраструктуры.
9. Любой дорогостоящий вычислительный запуск или внешне публикуемый результат требует предварительного явного разрешения пользователя.
