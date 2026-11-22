# После missing-stages001 — предложение, без автоматического запуска

2026-11-22. GO_DESIGN_ONLY; новый GPU campaign не выполнялся.
Полное закрытие FP32backward+BF16+timing имеет недостаточно обоснованный fit300s.
A002 и её cache остаются неизменны; cumulative primitivePARTIAL, Gate004NO-GO.

Рекомендуется сначала утвердить меньшую кампанию FP32-only:

1. Отдельный ID, тот же T64/B1/H2/K=V32/nonzeroh0, два прежних betaрежима.
2. Reviewed private cache из complete A002groups, исключая unfinishedIR/.so;
   исправить только copiedgroup absolute paths. Сверить hashes/versions/SM.
3. Только chunkbackward6gradients, оба CPUoracle, finalmemoryqualification,
   затем2warmup/5repeat chunkforward/backward. Не добавлять BF16 в этот бюджет.
4. Те же512MiB/1024MiB/300s. Прикидка13–14новых компиляций≈130–170s не гарантия.
5. Перед запуском подготовить минимальный launcher и пересмотреть асинхронное
   завершение descendants: boundedobserver, unrelatedprocessuntouched, absolute
   deadlineincludingcleanup, сохранение ошибок. FrozenA002test не изменять.
6. Нужны новая явная авторизация меньшей матрицы и exact-source PASS_PRE_RUN.

После неё BF16 остаётся отдельной задачей. Альтернатива — новый обоснованный
бюджет для полного теста с явным утверждением пользователя. Не присваивать
FP32-only успеху fullprimitiveGO. Полные модели A/B, обучение и Gate004 не запускать.
