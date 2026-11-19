# FOUNDATION KERNEL003 evidence

`design001/` records a **static preflight stop**. It is not a GPU run directory.
No GPU kernels/FLA import/JIT/SDPA/model GPU tensors were launched in this stage.
One unintended legacy unit test ran two CPU optimizer steps; its result and
checkpoint hash are retained in design001 (not a GDN/model experiment). The final
regression excluded that test and all other optimizer/CUDA tests. Pytest collection
did query CUDA availability through old decorators; no GPU computation followed.
The proposed256MiB cap is incompatible with the default Triton autotuner's own
256MiB buffer plus live inputs.512MiB is a future proposal only.

Prospective source/config/fixtures: `experiments/FOUNDATION-KERNEL-003/`.
See design001 metadata for frozen Git/source hashes and verification records.

CPU replay, no FLA/Triton import or CUDA initialization:

```bash
.venv/bin/python tools/audit_foundation_kernel003.py
.venv/bin/python -m pytest -q tests/test_foundation_kernel003.py
```

The current GPU launcher deliberately refuses this memory contract before any
GPU API. A future approved continuation must use a new amendment/config, not edit
the frozen failed design to create an apparent successful original experiment.
