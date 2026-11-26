# Environment & Reproducibility Guide

## 1. Recorded Local Hardware & Software Environment

From [`infrastructure/ENVIRONMENT.md`](../../infrastructure/ENVIRONMENT.md), [`pyproject.toml`](../../pyproject.toml), and [`requirements-lock.txt`](../../requirements-lock.txt) (kept byte-identical):

- **OS:** Linux `6.6.114.1-microsoft-standard-WSL2` x86_64
- **CPU:** AMD Ryzen 7 170 with Radeon Graphics (4 logical CPUs)
- **GPU (not used in CI or governance checks):** NVIDIA GeForce RTX 4050 Laptop GPU, 6,438,780,928 B (~6141 MiB) VRAM, SM89, driver `591.62`, CUDA `13.0`
- **Python:** `3.12.13` in local `.venv/`
- **Core Python Packages (`requirements-lock.txt`):**
  - `torch==2.13.0` (`+cu130` local wheel), `triton==3.7.1`, `numpy==2.5.4`, `pytest==9.1.1`, `networkx==3.6.1`, `cuda-toolkit==13.0.3.0`
- **External FLA/einops Wheels (verified statically, never silently imported on CPU):**
  - `fla-core==0.6.0` (revision `413ad2c655ece57b94bc9ddc51fdbd43cf09d984`), `einops==0.8.2` (recorded in `experiments/FOUNDATION-MODEL-GATE004/PRE_RUN_REVIEW.json` & `FOUNDATION_MODEL_GATE004_PREPARATION.md`).

> **Note on Dependency Lockfiles:** `pyproject.toml` and `requirements-lock.txt` are Tier-1 frozen files (`PRESERVED_FILES.json`). Do **not** overwrite `requirements-lock.txt` or upgrade installed packages inside `.venv` without explicit Owner authorization.

## 2. Safe CPU-Only Setup (For CI or Clean Machines)

For CPU-only validation on Linux without CUDA hardware:

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv/bin/pip install numpy pytest networkx
```

To inspect package pins without modifying the local `.venv`, read `requirements-lock.txt` directly.

## 3. Safe Verification & Reproduction Commands (CPU-Only)

Always set `CUDA_VISIBLE_DEVICES=''` when verifying CPU code or saved artifacts:

```bash
# 1. Repository governance, links, registries, manifests & secret scan (stdlib-only)
python3 tools/verify_project_context.py

# 2. Compact onboarding context check (stdlib-only)
python3 tools/agent_context.py --check

# 3. Full curated CPU CI suite (py_compile + imports + verifier + 109 selected CPU tests, 1 deselected)
CUDA_VISIBLE_DEVICES='' .venv/bin/python tools/run_cpu_ci.py

# 4. Whitespace check
git diff --check
```

### Why `tools/run_cpu_ci.py` Runs Supervisor & Entrypoint Tests Separately

1. **Multi-thread fork constraint:** `experiments/FOUNDATION-MODEL-GATE004/tests/test_supervisor004.py` (5 tests) tests native process/signal timers and owned descendant cleanup. When invoked inside the same `pytest` process after PyTorch spawns OpenMP/intra-op threads, all 5 tests fail. Running `test_supervisor004.py` and `test_entrypoint004.py` in fresh single-thread processes passes 5/5 and 7/7 reliably.
2. **Point-in-time working-tree & local cache exclusion (`1` deselected test):** `tests/test_foundation_fp32_jit004.py::CacheAuditTests::test_complete_saved_audit_fresh_process_without_ML` asserts exact working-tree SHA256 matches against `results/foundation_fp32_jit_cache_audit_004/INPUT_STATE.json` (which hashed `.gitignore` from `2026-11-23`) and inspects local `/home/eldos/.cache/genesis/` directories absent in CI. `tools/run_cpu_ci.py` deselects that single test via `-k` without altering `tests/test_foundation_fp32_jit004.py` (the other 5 unit tests in that file still run).
3. **Legacy CUDA/optimizer test exclusions:** Tests such as `tests/test_lab.py`, `experiments/EXP-001/tests/test_memory.py`, `experiments/EXP-002/tests/test_baseline.py`, `experiments/EXP-003/tests/test_learning_pilot.py`, and legacy GPU supervisor suites reference CUDA devices, training steps, or local `/home/eldos/.cache/genesis/` paths not present in clean CI runners. Never run them blindly without checking scope and GPU authorization (`AGENTS.md` §5.5–5.6).

## 4. External Local Cache & Consumed Campaigns

- `/home/eldos/.cache/genesis/` contains private Triton compilation cache seeds (`foundation_kernel_003_deps/`), external single-use authorization records (`authorizations/`), and execution records (`execution_records/`).
- GPU campaigns (`FOUNDATION-KERNEL-003-A001`, `A002`, `FOUNDATION-FP32-BACKWARD-001/002/003/005`, `FOUNDATION-BF16-001`) are **consumed** (`DO NOT REPLAY`). Only their read-only CPU tensor audit scripts (e.g., `tools/audit_foundation_fp32_backward005_result.py` when the private cache seed exists locally) verify saved evidence.
- Checkpoint replay without retraining:
  - `CUDA_VISIBLE_DEVICES='' .venv/bin/python tools/replay_checkpoints.py results/gl0_smoke --device cpu` (reuses `genesis_lab/models.py` code).
