# После A002 — предложение, не разрешение на новый GPU-запуск

2026-11-22. A002 завершена PARTIAL. Claim и raw commit7561f70 неизменяемы.
Никакого resume/retry в A002, удаления claim или использования «оставшихся секунд».

Подтверждены official generic Triton FP32 recurrent/chunk forward matrices16each
на RTX4050SM89 с двумя CPU-oracle. Не подтверждены backward, BF16, полноценные
memory peaks/final free и steady-state timing. Это препятствие перед Gate004.

Следующее узкое предложение — отдельная кампания для **недостающих стадий**,
с новой авторизацией и frozen protocol; не новое обучение/архитектура:

1. Статически проверить сохранившийся Triton cache: source/version/GPU provenance,
   целостность завершённых артефактов. Не использовать незавершённую компиляцию
   как проверенный binary. Не удалять evidence или незаметно менять dependencies.
2. Разделить cold-compilation cost, warm correctness и steady-state performance.
   A002 уже потратила243.619s внутри завершённых compiler invocations; автоматическое
   повторение всего cold sweep рискует снова исчерпать бюджет до backward/BF16.
   Reuse cache, если будет выбран, явно зарегистрировать; такой запуск нельзя
   выдавать за независимый cold replay или ускорение архитектуры.
3. До GPU — обосновать новый bounded stage order для FP32 chunk gradients,
   BF16 forward/gradients, state continuation и memory finalization. Сохранить
   exact pinned math/dtypes/beta/tolerances, CPU gradient oracles и исключить
   превращение пропуска проверок в PASS. Никакого обещания времени по FLOPs.
4. Сначала оценить возможность уложиться в те же512MiB allocated/1024MiB free/300s.
   Если расчёт не позволяет — представить отдельный контракт заранее; не расширять
   автоматически. Новый source-bound review обязателен. Кэш не доказывает dtype
   или gradient correctness.
5. Только после полного primitiveGO — проект Gate004 для полных A/B, streaming/KV,
   prefill/decode, backward smoke и памяти. До этого Gate004 не запускать.

Сейчас разрешены только сохранение/CPU-аудит уже полученных данных. Не запускать
новые seeds, kernels, optimizer, языковое обучение, cloud jobs или push из этой
записки. A остаётся baseline; B не объявляется победителем на основании FP32
примитива. Old Gate001/Gate003/A001 результаты и thresholds сохраняются.
