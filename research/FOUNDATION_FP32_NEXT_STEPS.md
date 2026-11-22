# После FP32-BACKWARD001 — предложение, без автоматического запуска

2026-11-22. Одна попытка завершиласьPARTIAL доGPUworker. Все старые claims/raw/
cache сохраняются. Backward/gradients/memory/steadytiming/BF16 не квалифицированы.

Первое подтверждённое препятствие — mandatoryNVIDIAcompletion/observationtimeout:
корректный stdout есть, успешное завершение до2.9s окна не наблюдалось. Нельзя
заявлять, что NVIDIA не отвечала, или объяснять задержку CUDA/GDN/OOM.

Рекомендуемая следующая поправка — изменить prospective orchestration:

1. Сохранить те же2FP32cases,формулы/допуски/512MiB/1024MiB/300s и privatecache.
   Кэш ещё не прогревался; сверить456private и462original hashes повторно.
2. Запускать owned CUDAworker/intake первым, как в научной последовательности
   задания. Проверять UUID/SM89 и native driver/runtime через CUDAAPI внутри него.
3. Сделать внешний SMI telemetry отдельным boundedнаблюдением, которое само по
   себе не отменяет численную кампанию при наличии валидного CUDAintake. Заранее
   описать неполные thermal/clock metadata и их ограничения для timing. Не
   маскировать реальный intake/kernel/numerical/memory FAIL.
4. Проверить CPUмоками timeout/readableoutput/lateexit/lateparentobservation,
   сохранение stderr/traceback, boundedownedcleanup и fullabsolutedeadline.
5. Заморозить новый ID/protocol/source, получить independentPASS_PRE_RUN и новую
   явную авторизацию одной попытки. Старый claim не удалять/не использовать.

Это предложение, не исправление frozenпротокола и не разрешение на повтор.
Пока FP32неPASS, BF16Gate не запускать и полные модели A/B/Gate004 не запускать.
GPUне объявлять несовместимой по результату ошибки внешнего наблюдения.
