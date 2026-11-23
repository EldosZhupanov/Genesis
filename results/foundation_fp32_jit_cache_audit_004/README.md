# FOUNDATION-FP32-JIT-CACHE-AUDIT-004

Saved-file-only CPU audit; no ML imports/GPU/API/NVIDIA/JIT/compilation. Canonical
input HEAD5e3f11a9a3c51151996c2d2ae63a70220e66abd6. INPUT_STATE.json binds protected
tracked files and append-only live documents; historical caches remain read-only.

`run002/` is the current instrument derivation, source-bound by metadata.json and
the independent-review record. `run001/` retains preliminary CPU output generated
before the instrument's metadata/RECORD/partial-file checks were extended. It is
superseded, not a failed/new GPU campaign; no exact tool-version replay claim is
made for run001. Each derivation has its own SHA256.json and is never overwritten.

CPU replay (must choose a previously nonexistent child output):

```bash
cd /home/eldos/genesis_lab
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B tools/audit_foundation_fp32_jit004.py \
  --output results/foundation_fp32_jit_cache_audit_004/replay_unique
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python -B -m pytest -q tests/test_foundation_fp32_jit004.py
git diff --check
```

All fixture/ML binary payloads are hashed, not deserialized. Device/environment
fields come from frozen003 metadata, not current probing. Installed package
dist-info/RECORD and text sources are inspected without importing packages.

Results: GO_DESIGN_ONLY.67complete/11new CUBIN groups; no correct-backward proof.
300s completion NOT_JUSTIFIED.600s proposed ceiling is not authorized or guaranteed.
No training, optimizer, BF16, model gate, cloud or push. See research reports for
assumptions, unvisited specializations, scenario decomposition and future limits.
