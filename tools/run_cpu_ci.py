"""Curated CPU-only verification runner for GENESIS.

Enforces CUDA_VISIBLE_DEVICES='' and runs:
1. Python syntax compilation (`py_compile`) + core module import smoke check.
2. `tools/verify_project_context.py` and `tools/agent_context.py --check`.
3. Curated pure-CPU pytest subset (Group A: 11 files, 97 selected tests;
   deselects `test_complete_saved_audit_fresh_process_without_ML` because it checks
   the 2026-11-23 `INPUT_STATE.json` working-tree snapshot including `.gitignore`
   and external `/home/eldos/.cache/genesis/` directories).
4. Isolated fresh-process Gate004 supervisor/entrypoint tests (Group B: 2 files, 12 tests).
   Total selected CPU tests: 109 (97 + 5 + 7). `test_supervisor004.py` MUST run in
   a fresh single-threaded parent process before PyTorch initializes OpenMP/worker
   threads (`NOW.md` / `ENVIRONMENT_AND_REPRODUCIBILITY.md`).
"""
from __future__ import annotations

import argparse
import os
import py_compile
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PY_COMPILE_TARGETS = [
    "tools/verify_project_context.py",
    "tools/agent_context.py",
    "tools/run_cpu_ci.py",
    "src/genesis/foundation.py",
    "src/genesis/foundation_gdn.py",
    "src/genesis/foundation_model004.py",
    "src/genesis/memory_models.py",
    "genesis_lab/models.py",
]

IMPORT_MODULES = [
    "genesis.foundation",
    "genesis.foundation_gdn",
    "genesis.foundation_model004",
    "genesis.memory_models",
    "genesis_lab.models",
]

GROUP_A_CPU_TESTS = [
    "tests/test_foundation_costs.py",
    "tests/test_foundation_engineering.py",
    "tests/test_foundation_gate_analysis.py",
    "tests/test_foundation_fp32_jit004.py",
    "tests/test_foundation_fp32_backward005_result_audit.py",
    "tests/test_bf16_result_validation.py",
    "experiments/EXP-001/test_exp001_minimal.py",
    "experiments/EXP-003/tests/test_graph_design.py",
    "experiments/EXP-003/tests/test_learning_audit.py",
    "experiments/FOUNDATION-MODEL-GATE004/tests/test_model004.py",
    "results/foundation_model_precision_audit_001/tests/test_precision001.py",
]

GROUP_B_ISOLATED_TESTS = [
    "experiments/FOUNDATION-MODEL-GATE004/tests/test_supervisor004.py",
    "experiments/FOUNDATION-MODEL-GATE004/tests/test_entrypoint004.py",
]


def cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = f"{ROOT}{os.pathsep}{ROOT / 'src'}"
    return env


def run_step(label: str, cmd: list[str], env: dict[str, str]) -> None:
    print(f"==> {label}", flush=True)
    res = subprocess.run(cmd, cwd=ROOT, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"Step failed (rc={res.returncode}): {label}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run safe CPU-only GENESIS CI checks.")
    parser.add_argument("--skip-tests", action="store_true", help="Run syntax, imports, and context verifier only.")
    args = parser.parse_args()

    py = sys.executable
    env = cpu_env()

    try:
        print("==> py_compile check", flush=True)
        for rel in PY_COMPILE_TARGETS:
            p = ROOT / rel
            if not p.is_file():
                raise FileNotFoundError(f"Missing compile target: {rel}")
            py_compile.compile(str(p), doraise=True)

        run_step(
            "CPU import smoke check (torch CUDA uninitialized)",
            [
                py,
                "-B",
                "-c",
                "import torch; assert not torch.cuda.is_initialized(); "
                + "; ".join(f"import {m}" for m in IMPORT_MODULES)
                + "; assert not torch.cuda.is_initialized(); print('IMPORTS_OK')",
            ],
            env,
        )

        run_step("Verify project context, links, manifests, secrets", [py, "-B", "tools/verify_project_context.py"], env)
        run_step("Check agent onboarding context", [py, "-B", "tools/agent_context.py", "--check"], env)

        if not args.skip_tests:
            run_step(
                "Group A curated pure-CPU pytest suite (11 files; 1 point-in-time local-cache test deselected)",
                [
                    py,
                    "-B",
                    "-m",
                    "pytest",
                    "-q",
                    "-k",
                    "not test_complete_saved_audit_fresh_process_without_ML",
                    *GROUP_A_CPU_TESTS,
                ],
                env,
            )
            for isolated in GROUP_B_ISOLATED_TESTS:
                run_step(
                    f"Group B isolated process pytest: {isolated}",
                    [py, "-B", "-m", "pytest", "-q", isolated],
                    env,
                )

    except Exception as exc:
        print(f"CPU_CI_FAILED: {exc}", file=sys.stderr)
        return 1

    print("CPU_CI_PASSED", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
