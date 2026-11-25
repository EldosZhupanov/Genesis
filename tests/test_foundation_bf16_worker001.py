"""Hermetic CPU subprocess integration of actual BF16 worker entrypoint."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import pytest
from tools import foundation_bf16_001 as g

def run_mock(tmp_path,fault=''):
    output=tmp_path/'owned_mock';env={**os.environ,'CUDA_VISIBLE_DEVICES':'','GENESIS_BF16_CPU_FAULT':fault,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','PYTHONDONTWRITEBYTECODE':'1'}
    p=subprocess.run([sys.executable,'-B',g.__file__,'cpu-mock-worker','--output',str(output),'--started',str(time.monotonic())],env=env,cwd=g.ROOT,capture_output=True,text=True,timeout=25)
    return p,output,json.loads((output/'WORKER_SUMMARY.json').read_text())

def test_full_actual_entrypoint(tmp_path):
    p,out,s=run_mock(tmp_path);assert p.returncode==0,p.stderr
    assert s['execution_scope']=='CPU_MOCK_NOT_GPU' and s['GPU_BF16']=='NOT_TESTED'
    assert s['BF16_GATE']=='GO' and s['OVERALL_PRIMITIVE_GATE']=='NOT_TESTED_CPU_MOCK'
    events=[json.loads(x) for x in (out/'events.jsonl').read_text().splitlines()]
    assert all(e['execution_scope']=='CPU_MOCK_NOT_GPU' for e in events)
    witnesses=[e for e in events if e['stage']=='witness'];assert len(witnesses)==17
    assert len({e['path'] for e in witnesses})==17
    for e in witnesses:assert hashlib.sha256((out/e['path']).read_bytes()).hexdigest()==e['sha256']
    assert sum(e['stage']=='comparison' for e in events)==104
    assert sum(e['stage']=='gradient_norm' for e in events)==24
    assert sum(e['stage']=='gradient_pass' for e in events)==4
    assert sum(e['stage']=='timing' for e in events)==6
    assert sum(e['stage']=='repeatability' for e in events)==2
    assert not any(e['stage']=='compiler_begin' for e in events)
    for case in ('unit','negative'):
        assert [(e['case'],e['repeat']) for e in events if e['stage']=='gradient_pass' and e['case']==case]==[(case,0),(case,1)]
    import torch
    for e in witnesses:
        data=torch.load(out/e['path'],map_location='cpu',weights_only=True)
        if e['path'].endswith('gradients.pt'):
            assert len(data['gradients'])==6
            for i,t in enumerate(data['gradients']):assert t.dtype==(torch.bfloat16 if i<3 else torch.float32) and torch.isfinite(t).all() and t.double().norm()>0
    assert not torch.cuda.is_initialized()

@pytest.mark.parametrize('fault,phase',[('dtype','RECURRENT_FORWARD'),('shape','RECURRENT_FORWARD'),('nan','RECURRENT_FORWARD'),('inf','RECURRENT_FORWARD'),('missing_gradient','CHUNK_BACKWARD'),('mismatch','CHUNK_FORWARD')])
def test_negative_full_entrypoint_stops(tmp_path,fault,phase):
    p,out,s=run_mock(tmp_path,fault);assert p.returncode==2
    assert s['BF16_GATE']=='NO-GO' and s['first_error']['phase']==phase
    events=[json.loads(x) for x in (out/'events.jsonl').read_text().splitlines()]
    assert not any(e['stage'] in ('gradient_pass','timing') for e in events)
    assert len([e for e in events if e['stage']=='error'])==1
    if fault in ('dtype','shape','nan','inf'):
        failed=[e for e in events if e['stage']=='witness' and e['path'].startswith('witnesses/errors/')]
        assert len(failed)==1 and (out/failed[0]['path']).is_file()
        assert hashlib.sha256((out/failed[0]['path']).read_bytes()).hexdigest()==failed[0]['sha256']

@pytest.mark.parametrize('fault',['save','journal'])
def test_logging_failure_not_numeric_pass(tmp_path,fault):
    p,out,s=run_mock(tmp_path,fault);assert p.returncode==2
    assert s['LOGGER_INTEGRATION']=='HARNESS_LOGGING_FAIL' and s['BF16_GATE']=='NO-GO'
    assert (out/'HARNESS_LOGGING_FAILURE.json').is_file()

def test_input_dtype_shape_and_finite_contract():
    import torch
    data=torch.load(g.DESIGN/'fixture_unit.pt',map_location='cpu',weights_only=True);xs=data['inputs']
    g.validate_inputs(xs)
    for changed in ([xs[0].float(),*xs[1:]],[xs[0][:,:-1],*xs[1:]],[xs[0]*float('nan'),*xs[1:]]):
        with pytest.raises(AssertionError):g.validate_inputs(changed)
    with pytest.raises(AssertionError,match='Missing'):g.checked(None,xs[0],{'atol':1,'rtol':1})
