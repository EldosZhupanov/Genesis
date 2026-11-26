# Gate004 CPU preparation evidence

No GPU/API/NVIDIA/FLA execution, JIT, training or optimizer execution. Current
model GPU compatibility, performance and allocated VRAM are NOT_TESTED.
The inherited FP32/BF16 primitive GO remains unchanged within its old scope.

Read `research/FOUNDATION_MODEL_GATE004_PREPARATION.md` and the new protocol.

Safe CPU replay in NEW preparation directories only:

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B tools/foundation_model_gate004.py cpu-integration --output results/foundation_model_gate004/preparation/NEW_CPU_ONLY_DIRECTORY
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q experiments/FOUNDATION-MODEL-GATE004/tests/test_model004.py tests/test_foundation_engineering.py tests/test_foundation_costs.py
# Fresh process, independent of Torch suite (parent fork/alarm isolation):
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q experiments/FOUNDATION-MODEL-GATE004/tests/test_supervisor004.py experiments/FOUNDATION-MODEL-GATE004/tests/test_entrypoint004.py
```

Do not re-run the one-time preparer: it requires a nonexistent private cache and
exclusive output files. Historical original/private caches remain immutable.
The `execute` CLI intentionally refuses and creates no campaign claim.

Records:

- cpu_integration001: retained FAIL, inherited supervisor allowed only one worker.
- cpu_integration002/003: new ordered-supervisor tiny A/B PASS (003 final source).
- cpu_integration_negative001: intentional missing-gradient B FAIL after A PASS;
  one attempt each, owned_remaining=[], retained stdout/stderr and first error.
- cpu_scaleS001: actual full parameter counts; A short CPU checks PASS, B stops
  at full/token FP32 mismatch. No subsequent-stage PASS inferred for this run.
- SCALE_S_B_ROUNDOFF_DIAGNOSIS and _002: FP32 reproduction, FP64-tensor mixed-gate
  diagnostic. _002 adds full/logit/layer/state .pt witnesses, old run not backfilled.
- CPU_BF16_CALIBRATION_001/002: full-scale CPU rounding/gradient diagnostics, not
  GPU-operator checks. _002 records actual projected operator strides. Draft model
  numerical targets are NOT accepted after these observed B discrepancies.
- MODEL_LAYOUTS_002: actual full parameter dtypes/strides, SDPA inputs, state storages,
  CPU operator boundary snapshots. No GPU memory/layout PASS is inferred.
- MODEL_LAYOUTS.log: initial import-guard failure retained. A controlled fresh
  CPU_META_IMPORT_GUARD_DIAGNOSIS shows Torch meta parameter construction lazily
  imports installed Triton Python, with CUDA uninitialized and FLA absent. No
  JIT/kernel execution or cache mutation. The002 ledger avoids that meta call;
  worker/mock paths independently assert no backend import. Do not claim that
  no Triton module was imported anywhere in CPU preparation.
- CPU_REGRESSION_FINAL:31PASS; FRESH_ENTRY_SUPERVISOR_FINAL:12PASS. No default
  all-repository green claim; historical phase FAILs and fork warnings unchanged.

Primary scale-S B failure initially recorded maxabs/assert trace but not token
tensor. New _002 diagnostic supplies reproducible tensor evidence under its own
ID. This limitation in the first record is not repaired retrospectively.

All model weights remain unchanged during checks. CPU seed40004 is initialization
provenance, not a new stochastic model experiment or evidence of language quality.
