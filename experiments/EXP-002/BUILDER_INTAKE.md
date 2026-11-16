# EXP-002 intake

Mode B with bounded qualification evidence. Owner asks whether the existing
Transformer can learn query-dependent recall, not for a new architecture.
Start clean69e1f8e; branch research/exp-002-baseline-learning. Preserve EXP-001
evaluatedb5a106b/rawf05cf81 and protected byte inventory. No push.

Read-only dependency map: MemoryLM -> unchanged transformer.py; query positions
from data_mqar/experiment_metrics define old classification semantics. New
baseline_tasks.py constructs smaller fixed-alphabet data and interventions,
independently checked by old grammar parser. baseline_learning.py orchestrates
only Transformer via EXP-002/run.py. Old memory_experiment helper supplies JSON,
timer/CUDA counters. New tests cover this boundary, not a parallel model core.

Plan: diagnostics/tests; source/protocol freeze and independent review; opaque
final-test/data commitment; tiny gate; bounded one-factor calibration; selected
fresh training; checkpoint freeze; final-test opening/audit; factual report.
Do not modify EXP-001 source/config/data, RMSNorm/RoPE or add services/kernels.
Budget and stop conditions in PROTOCOL. Failed memorization blocks progression.
No automatic multi-seed inference or claim of statistical superiority.
