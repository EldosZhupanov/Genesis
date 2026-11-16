# Current state — 2026-11-16

Active owner task: build four ~1.1M models and real MQAR, run only a bounded
seed42 pilot, no multi-seed series/push/publication. Branch research/exp-001-memory.
Pre-work snapshot119c093; external98-file/Git backup recorded in
[Builder intake](experiments/EXP-001/BUILDER_INTAKE.md).

Canonical new bench: [EXP-001 README](experiments/EXP-001/README.md),
[prospective protocol](experiments/EXP-001/PILOT_PROTOCOL.md),
[src/genesis/memory_models.py](src/genesis/memory_models.py).
Transformer/Delta/GatedDelta/Hybrid, RMSNorm/SwiGLU, RoPE attention, explicit
matrix+convolution+KV cache; independent grammar oracle, train/eval/replay CLI.
Parameter counts1101888/1097672/1099216/1099600; not equal compute.

Exact NotebookLM user message is now preserved in research/reports/RPT-002,
not reconstructed. See [updated scientific audit](research/audit_001.md#7-дополнение-после-получения-отчёта-и-нового-задания-2026-11-16).
SEA is State–Evidence–Access SURVEY. Impossibility Triangle remains withdrawn.
Core-1 now has a description, but no effectiveness evidence. Its ParaTTT/Hyena/
MoE/BitLinear scale-up is excluded from this owner's bounded pilot.

Current stage: full preflight tests, independent review, then source/config
freeze before cost calibration and seed42 pilot. No pilot outcomes yet.
Calibrate2steps per family and smoke eval cost; no quality-based tuning.
Pilot100steps, shared MQAR,38 valid task cells; caps100s calibration/720s pilot.
A chance-level result cannot support architectural superiority.

Preserve all old GL0, SG-GDN and single-query EXP-001 evidence. Their original
protocols remain historical; new user-directed design is PILOT_PROTOCOL.md.
No Ising Engine source changes. Next after pilot: independent raw/checkpoint
audit, factual status/handoff and measured estimate for a future owner-approved
series. Do not automatically run additional seeds or alter failed conditions.
