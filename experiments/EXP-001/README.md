# EXP-001 — canonical MQAR memory bench

Current scope is the owner's four-model MQAR pilot, not the historical
single-query design in PROTOCOL.md / AUDIT_AMENDMENT_001.md. Those files and
`src/genesis/exp001_models.py` remain immutable historical evidence. GL0 is
separate. The current source of experiment conditions is
[PILOT_PROTOCOL.md](PILOT_PROTOCOL.md).

Completed pilot: [RESULT.md](RESULT.md); integrity/CPU replay PASS,
no useful recall learning or hybrid advantage. Frozen evaluated source b5a106b,
raw results f05cf81. See [handoff](BUILDER_HANDOFF.md) and
[documentation correction](CORRECTION_001.md). Full-attention prefill cache
overretains QKV backing storage; do not claim optimized-cache superiority.

Canonical implementation: `src/genesis/{transformer,delta_memory,gated_delta,
hybrid,memory_models,data_mqar,memory_experiment,experiment_metrics}.py`.
`run.py` is a thin entry point; `evaluate.py` checks raw labels, metrics,
source hashes and optional checkpoint replay. No official code was copied.

```bash
cd /home/eldos/genesis_lab
.venv/bin/python -m pytest -q
timeout --kill-after=5 105 .venv/bin/python experiments/EXP-001/run.py \
  --config experiments/EXP-001/configs/calibration.json \
  --out results/EXP-001/calibration_001 --device cuda --calibration
timeout --kill-after=5 725 .venv/bin/python experiments/EXP-001/run.py \
  --config experiments/EXP-001/configs/pilot_seed42.json \
  --out results/EXP-001/pilot_001 --device cuda
.venv/bin/python experiments/EXP-001/evaluate.py results/EXP-001/pilot_001 --replay-device cpu
```

The commands above record the executed paths; both names already exist.
For a newly authorized repetition, choose a new output ID. Audit/replay alone
is read-only and may be repeated. Run directories must be new. Do not overwrite negative
results. Freeze sources/config and independent preflight before a pilot.
`results/EXP-001/` owns raw evidence; this directory's `results/` contains only
navigation/interpretation. A future multi-seed series needs owner approval.
