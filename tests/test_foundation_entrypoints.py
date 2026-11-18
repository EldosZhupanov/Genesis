"""CLI syntax/import guard. --help must never initialize torch, FLA or CUDA."""
import ast
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('name',['foundation_gate_gpu.py','foundation_gate_watch.py',
                               'prepare_foundation_deps.py','analyze_foundation_gate.py'])
def test_gate_entrypoint_parses_and_help_exits_without_gpu(name):
    path=ROOT/'tools'/name
    ast.parse(path.read_text())
    result=subprocess.run([sys.executable,str(path),'--help'],cwd=ROOT,
                          env={**os.environ,'CUDA_VISIBLE_DEVICES':''},
                          capture_output=True,text=True,timeout=5)
    assert result.returncode==0,result.stderr
    assert 'usage:' in result.stdout and not result.stderr
