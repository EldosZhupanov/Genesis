# Current state — 2026-11-16

Owner task COMPLETE within bounded scope: four ~1.1M reference decoders + real four-query MQAR, tests, seed42 pilot, CPU replay and evidence handoff.
Branch research/exp-001-memory. Snapshot119c093, instrument freezeb5a106b, raw resultsf05cf81. No push/publication. Ising Engine untouched.

Start: [GENESIS_STATUS](GENESIS_STATUS.md), [EXP-001 RESULT](experiments/EXP-001/RESULT.md), [handoff](experiments/EXP-001/BUILDER_HANDOFF.md).
Canonical src/genesis/memory_models.py; runner experiments/EXP-001/run.py. Legacy GL0 and single-query EXP-001 remain historical evidence.

43 tests PASS; all4 pilot COMPLETE580.570s, calibration24.700s.100 steps/51,200 train tokens each, same76 test examples/304 queries. Transformer3/304, Delta1/304, GatedDelta4/304, Hybrid0/304. No useful recall learning or quality advantage. All0/76 sequence EM,0/38 overwritten-key correct. CPU checkpoint replay1216/1216 PASS, separate raw agent review PASS.

Full attention prefill V view retains QKV backing storage: actual12MiB@2048; compact K+V floor6MiB is not a measured optimized baseline. No memory superiority claim. Sequential PyTorch scans are not official fused GDN. Parameter matching != equal compute. Single seed gives no initialization variance. Current test is exposed. No source rescue/retry occurred.

NotebookLM compound user report preserved exactly as RPT-002. Core-1 effectiveness unverified; Impossibility Triangle withdrawn; SEA survey != Sparse SEA. Scientific audit has additive section7; see EXP-001/CORRECTION_001.md.

Next question (NOT automatically launched): can the Transformer learn reliable key-dependent recall in a baseline-only qualification? Tiny overfit, fresh validation/query controls and prospective budget before another series. Fix KV storage before a memory comparison. Resource estimates/limits in RESULT. No full training, multi-seed series or Core-1 expansion authorized automatically.
