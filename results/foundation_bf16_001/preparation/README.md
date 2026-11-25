# FOUNDATION-BF16-001 CPU-only preparation

No GPU execution, CUDA API probing, FLA/Triton import or JIT is authorized here.
CPU mock evidence cannot establish GPU BF16 correctness. Source/config/protocol
and private-cache seed hashes are under experiments/FOUNDATION-BF16-001/.

Safe CPU replay (read-only mathematical audit; tests use temporary outputs):

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m tools.audit_foundation_bf16_001
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q tests/test_foundation_bf16_supervisor001.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q tests/test_foundation_bf16_worker001.py
```

Run supervisor and Torch worker tests as separate fresh processes. Re-running
fixture/cache construction in-place is intentionally refused: preserve its
frozen files. CPU_INTEGRATION_002 is the final scoped CPU mock;001 is retained
pre-freeze development evidence (see DEVELOPMENT_RECORD.md). Future run001/claim
must remain absent throughout preparation. Execution script is NOT permission.
