# EXP-002 — диагностика обучения Transformer

2026-11-16, prospective entry before research training. Model/source EXP-001
unchanged; all70 protected files hashed. New branch from clean69e1f8e.

## Проверки до обучения

14 новых тестов PASS (7.22s). Full-vocabulary target находится на query-key
position; он видит собственный ключ и предыдущие WRITE, включая overwrite.
Это same-position classification: автоматический next-token shift был бы
ошибкой для данной грамматики. Supervision только на нужных позициях;
gradient logits вне них равен нулю. Loss совпадает с явно выбранными query CE.

RoPE проверен независимыми скалярными sin/cos и относительными dot products;
SDPA — явной causal softmax-матрицей. Изменение последнего query не меняет
предшествующие logits; streaming endpoint совпадает с full. Отдельные примеры
проверяют изменение ответов при permutation/order/overwrite и разделение
binding-типов. Тестируется отказ в final access до Git freeze.

Ошибки shift/mask/RoPE/генератора на этих проверках **не обнаружены**.
Это не доказательство отсутствия всех ошибок. Старый пилот показал концентрацию
выходов на отдельных value IDs: объяснение через обучение частотного prior
правдоподобно, причина не установлена. Архитектура не изменяется ради успеха.

## Предстоящая проверка

[Протокол](../experiments/EXP-002/PROTOCOL.md): tiny16/paired queries>=99%,
затем10 ограниченных one-factor настроек, новая fresh training pool и final
test с procedural seal. Active alphabets малы, vocabulary275/model unchanged.
Никакие данные EXP-001 не используются для выбора параметров. Все результаты,
включая неудачу tiny и stress failures, будут добавлены после заморозки.
Полного или многосидового обучения нет.

## Предзапусковая ревизия нового инструмента

До research training отдельный read-only reviewer нашёл ошибки именно в новом
EXP-002: FAILED tiny/fresh мог стать COMPLETE фазы; аудитор не обрабатывал
failed-step accounting и не пересчитывал все verdict/validation integrity gates.
Это исправлено до заморозки. Добавлены намеренные forward/control failures,
проверка nonzero CLI exit, подмена validation-примера/вердикта и all-failed
selection. Новые24 теста PASS (7.11s); повторная агентная ревизия PASS.
Эти ошибки не являются объяснением старого EXP-001: его код не изменялся.
