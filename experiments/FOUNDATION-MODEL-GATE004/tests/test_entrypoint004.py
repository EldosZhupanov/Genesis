"""Fresh stdlib-only subprocess qualification; run separately from Torch tests."""
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest

ROOT=Path(__file__).resolve().parents[3]
ENTRY=ROOT/'tools/foundation_model_gate004.py'


def test_gpu_phase_refuses_before_claim(tmp_path):
    before=set((ROOT/'results/foundation_model_gate004').rglob('*'))
    r=subprocess.run([sys.executable,'-B',str(ENTRY),'execute'],cwd=ROOT,capture_output=True,text=True,timeout=10)
    assert r.returncode!=0 and 'GO_DESIGN_ONLY' in r.stderr
    assert before==set((ROOT/'results/foundation_model_gate004').rglob('*'))


@pytest.mark.parametrize('fault',['dtype','shape','nan','loss_nan','missing_gradient','mismatch'])
def test_actual_worker_negative(fault,tmp_path):
    output=tmp_path/'worker'
    r=subprocess.run([sys.executable,'-B',str(ENTRY),'cpu-worker','--output',str(output),
                      '--family','B','--fault',fault],cwd=ROOT,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'2'},capture_output=True,text=True,timeout=30)
    assert r.returncode==2,(r.stdout,r.stderr)
    data=json.loads((output/'SUMMARY.json').read_text())
    assert data['CPU_CORRECTNESS']=='FAIL' and data['GPU_MODEL']=='NOT_TESTED'
    assert data['first_error']['traceback']
    events=[json.loads(s) for s in (output/'events.jsonl').read_text().splitlines()]
    assert events[-1]['stage']=='error'
