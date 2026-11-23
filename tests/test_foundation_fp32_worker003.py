"""Torch CPU-only tests; subprocess parent/worker integration is separately isolated."""
import json
import os
from pathlib import Path
import subprocess
import sys
import hashlib
import pytest
from tools import foundation_fp32_backward003 as g


def integration(path,fault=None):
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1'}
    args=[sys.executable,'-B','-m','tools.foundation_fp32_cpu_integration003',str(path)]
    if fault:args+=['--fault',fault]
    return subprocess.run(args,cwd=g.ROOT,env=env,capture_output=True,text=True,timeout=90)


def test_full_real_worker_entrypoint_with_cpu_mocks(tmp_path):
    import torch
    out=tmp_path/'CPU_MOCK';p=integration(out);assert p.returncode==0,p.stdout+p.stderr
    status=json.loads((out/'SUMMARY.json').read_text());events=g.events_at(out)
    assert status['execution_scope']=='CPU_MOCK_NOT_GPU' and status['LOGGER_INTEGRATION']=='PASS'
    assert status['SUPERVISOR']=='PASS' and status['FP32_GATE']=='GO' and status['owned_remaining']==[]
    assert status['BF16']=='NOT_TESTED' and status['OVERALL_PRIMITIVE_GATE']=='PARTIAL'
    assert all(x['execution_scope']=='CPU_MOCK_NOT_GPU' for x in events)
    stages=[x['stage'] for x in events]
    assert stages.index('cuda_intake_verified')<stages.index('FLA_import')<stages.index('backward_begin')
    witnesses=[x for x in events if x['stage']=='witness'];assert len(witnesses)==9
    assert len({x['path'] for x in witnesses})==9
    for x in witnesses:assert hashlib.sha256((out/x['path']).read_bytes()).hexdigest()==x['sha256']
    names=set(g.base.NAMES);passes=[x for x in events if x['stage']=='gradient_pass']
    assert [(x['case'],x['repeat']) for x in passes]==[(c,r) for c in g.settings()['cases'] for r in (0,1)]
    for case in g.settings()['cases']:
        for repeat in (0,1):
            tag=case+'/repeat'+str(repeat)
            grad=torch.load(out/'witnesses'/tag/'gradients.pt',weights_only=True,map_location='cpu')['gradients']
            assert len(grad)==6 and all(torch.isfinite(x).all() and x.norm()>0 for x in grad)
            norms=[x for x in events if x['stage']=='gradient_norm' and x['tag']==tag]
            assert len(norms)==12 and {x['name'] for x in norms}==names
            for oracle in ('scan','triangular'):
                comparisons=[x for x in events if x['stage']=='comparison' and x['label'].startswith(tag+'/'+oracle+'/')]
                assert len(comparisons)==8 and all(x['pass_'] for x in comparisons)
            witness_index=next(i for i,x in enumerate(events) if x['stage']=='witness' and x['path']==f'witnesses/{tag}/forward.pt')
            back_index=next(i for i,x in enumerate(events) if x['stage']=='backward_begin' and x['tag']==tag)
            assert witness_index<back_index
    timing=[x for x in events if x['stage']=='timing'];assert len(timing)==4
    assert all(len(x['samples'])==5 for x in timing)
    assert len(torch.load(out/'witnesses/timings.pt',weights_only=True)['timings'])==4
    assert not (out/'HARNESS_LOGGING_FAILURE.json').exists() and not (out/'HARD_DEADLINE.jsonl').read_text()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('fault',['save','journal'])
def test_actual_worker_logging_fault_never_gpu_failure_or_pass(tmp_path,fault):
    out=tmp_path/fault;p=integration(out,fault);assert p.returncode==2,p.stdout+p.stderr
    status=json.loads((out/'SUMMARY.json').read_text())
    assert status['LOGGER_INTEGRATION']=='HARNESS_LOGGING_FAIL' and status['FP32_GATE']=='NO-GO'
    assert status['FP32_BACKWARD']=='NOT_TESTED' and status['GRADIENTS']=='NOT_TESTED'
    assert status['first_error']['phase']=='HARNESS_LOGGING' and status['owned_remaining']==[]
    assert (out/'HARNESS_LOGGING_FAILURE.json').exists()
    assert not any(x['stage']=='backward_begin' for x in g.events_at(out))


@pytest.mark.parametrize('payload',[{'path':'witnesses/no.pt','sha256':'bad'},{'source':'overwrite'},{'x':object()}])
def test_real_journal_failure_closed(tmp_path,payload):
    j=g.WitnessJournal(tmp_path)
    with pytest.raises(g.JournalFailure):j(tmp_path/'events.jsonl','worker','witness' if 'path' in payload else 'test',**payload)
    assert j.failure['status']=='HARNESS_LOGGING_FAIL'
    assert (tmp_path/'HARNESS_LOGGING_FAILURE.json').exists()
