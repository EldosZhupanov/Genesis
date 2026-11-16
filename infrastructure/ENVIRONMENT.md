# Спецификация аппаратной и программной инфраструктуры (`infrastructure/ENVIRONMENT.md`)

## 1. Локальное вычислительное окружение
- **Хост / ОС:** `Linux 6.6.114.1-microsoft-standard-WSL2 x86_64`
- **CPU:** `AMD Ryzen 7 170 with Radeon Graphics` (4 логических ядра `CPU 0..3`, 2 потока на ядро)
- **GPU:** `NVIDIA GeForce RTX 4050 Laptop GPU` (`6141 MiB` VRAM, драйвер `591.62`, `CUDA 13.0`)
- **Виртуальное окружение Python:** `/home/eldos/genesis_lab/.venv`
  - `Python 3.12.13`
  - `torch==2.13.0+cu130`
  - `numpy==2.5.4`
  - `pytest==9.1.1`
  - Полный список закреплён в [`requirements-lock.txt`](../requirements-lock.txt).

## 2. Статус интеграции Google NotebookLM (Задание 002)
- В текущей сессии агента отсутствует прямой интерфейс управления открытой вкладкой браузера Windows (CDP-порты `9222/9223` не экспортированы в WSL2, браузерный плагин не подключён к локальному профилю).
- Авторизация пользователя не запрашивалась и не обходилась.
- Исходные статьи загружаются в пользовательский блокнот `GENESIS LAB` в NotebookLM по списку [`research/notebooklm_sources.txt`](../research/notebooklm_sources.txt), а все проверенные библиографические сведения, DOI/arXiv ID и статусы верификации хранятся локально в [`research/sources/VERIFICATION_REGISTRY.md`](../research/sources/VERIFICATION_REGISTRY.md) и [`research/literature_matrix.csv`](../research/literature_matrix.csv).
