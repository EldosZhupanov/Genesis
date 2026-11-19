"""CPU-only A001 harness qualification. No CUDA availability or optimizer calls."""
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
import torch

from tools.foundation_kernel003_a001 import (AMEND,arm_watchdog,classify,compare,contract,
    final_observation_failure,final_status,record_failure,sample_memory,settings,smi_query,worker)


def fake_cuda(free=2*2**30,peak=100,reserved=600*2**20):
    return SimpleNamespace(mem_get_info=lambda:(free,6*2**30),memory_allocated=lambda:100,
        memory_reserved=lambda:reserved,max_memory_allocated=lambda:peak,
        max_memory_reserved=lambda:reserved)


def test_new_contract_has_space_for_flush_live_workspace_and_reserve():
    c=settings();contract(c)
    for x in c['memory_estimates']:
        assert x['estimated_allocated_bound_bytes']==sum(x[k] for k in (
            'payload_bytes','modelled_workspace_adjoint_bytes','triton_autotune_l2_flush_bytes','allocator_autotune_reserve_bytes'))
        assert x['triton_autotune_l2_flush_bytes']==256*2**20
        assert x['allocator_autotune_reserve_bytes']==128*2**20
        assert 384*2**20<x['estimated_allocated_bound_bytes']<512*2**20
    with pytest.raises(ValueError):contract(c|dict(max_additional_allocated_bytes=256*2**20))


def test_exact_bytes_survive_later_allocator_failure():
    cuda=fake_cuda();cuda.memory_reserved=lambda:(_ for _ in ()).throw(RuntimeError('counter failure'))
    events=[]
    with pytest.raises(RuntimeError):sample_memory(cuda,lambda s,**v:events.append((s,v)),0,settings(),'intake')
    assert len(events)==1 and events[0][0]=='cuda_bytes'
    assert events[0][1]['free_bytes']==2*2**30


@pytest.mark.parametrize('free,peak',[(1024*2**20-1,100),(2*2**30,512*2**20+1)])
def test_memory_failures_are_logged_before_decision(free,peak):
    events=[]
    with pytest.raises(MemoryError):sample_memory(fake_cuda(free,peak),lambda s,**v:events.append(s),0,settings(),'test')
    assert events==['cuda_bytes','allocator_bytes']


def test_reserved_is_distinct_from_allocated_and_threshold_inclusive():
    events=[]
    sample_memory(fake_cuda(1024*2**20,512*2**20),lambda s,**v:events.append((s,v)),0,settings(),'test')
    assert events[-1][1]['reserved']==600*2**20
    assert events[-1][1]['peak_allocated']==512*2**20


def test_shape_broadcast_and_zero_gradient_cannot_pass():
    with pytest.raises(AssertionError):compare(torch.ones(1),torch.ones(2),dict(atol=0.,rtol=0.))
    z=torch.zeros(10);e=torch.full((10,),1e-7)
    assert not compare(z,e,dict(atol=2e-6,rtol=.02),relative_limit=.02)['pass_']
    assert compare(e,e,dict(atol=0.,rtol=0.))['pass_']


def test_no_go_cannot_be_downgraded_by_final_timeout():
    assert classify(TimeoutError())=='PARTIAL'
    assert classify(AssertionError())=='NO-GO'
    for status in ('GO','PARTIAL','NO-GO'):
        result=final_status(dict(OVERALL_KERNEL_GATE=status),dict(exit_code=-9,elapsed_s=299,SIGKILL=True))
        assert result['OVERALL_KERNEL_GATE']==('NO-GO' if status=='NO-GO' else 'PARTIAL')
    good=dict(exit_code=0,elapsed_s=10,SIGTERM=False,SIGKILL=False)
    assert final_status(dict(OVERALL_KERNEL_GATE='GO'),good)['OVERALL_KERNEL_GATE']=='GO'
    assert final_status(dict(OVERALL_KERNEL_GATE='GO'),good|dict(external_error='fail'))['OVERALL_KERNEL_GATE']=='PARTIAL'
    assert final_status(dict(OVERALL_KERNEL_GATE='GO'),good|dict(cleanup={'outcome':'ERROR'}))['OVERALL_KERNEL_GATE']=='PARTIAL'


def test_external_timeout_preserves_partial_raw_bytes():
    events=[]
    def fail(*args,**kwargs):raise subprocess.TimeoutExpired(args[0],1,output=b'partial GPU row',stderr=b'partial diagnostic')
    with pytest.raises(subprocess.TimeoutExpired):
        smi_query('uuid','test',lambda:1,lambda s,**v:events.append(v),fail)
    assert events[0]['stdout']=='partial GPU row'
    assert events[0]['stderr']=='partial diagnostic'
    assert events[0]['returncode'] is None and events[0]['call_end']>=events[0]['call_start']


@pytest.mark.parametrize('initial',['GO','PARTIAL','NO-GO'])
def test_final_observation_unavailable_and_observed_violation_are_distinct(initial):
    s=dict(OVERALL_KERNEL_GATE=initial,MEMORY_BUDGET='PASS',first_error={'message':'original'})
    final_observation_failure(s,RuntimeError('counter unavailable'))
    assert s['MEMORY_BUDGET']=='NOT_TESTED'
    assert s['OVERALL_KERNEL_GATE']==('NO-GO' if initial=='NO-GO' else 'PARTIAL')
    assert s['first_error']['message']=='original'
    final_observation_failure(s,MemoryError('observed cap violation'))
    assert s['MEMORY_BUDGET']=='FAIL' and s['OVERALL_KERNEL_GATE']=='NO-GO'


def test_bf16_failure_preserves_fp32_completed_evidence():
    s=dict(RECURRENT_KERNEL='PASS',CHUNK_KERNEL='PASS',GRADIENTS='PASS',BF16='NOT_TESTED')
    record_failure(s,'CHUNK_KERNEL','bf16',AssertionError('mismatch'))
    assert all(s[k]=='PASS' for k in ('RECURRENT_KERNEL','CHUNK_KERNEL','GRADIENTS'))
    assert s['BF16']=='FAIL' and s['OVERALL_KERNEL_GATE']=='NO-GO'


def test_watchdog_reaps_uncooperative_own_process():
    child=subprocess.Popen([sys.executable,'-c',
       'import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);print("READY",flush=True);time.sleep(20)'],
       stdout=subprocess.PIPE,text=True,start_new_session=True)
    events=[];alarms=[]
    try:
        assert child.stdout.readline().strip()=='READY'
        started=time.monotonic()
        alarms=arm_watchdog(child.pid,started,lambda s,**v:events.append(s),.15,.3)
        child.wait(timeout=2)
        assert child.returncode==-signal.SIGKILL
        assert events==['SIGTERM','SIGKILL']
        assert time.monotonic()-started<1.5
    finally:
        if child.poll() is None:child.kill();child.wait()
        for alarm in alarms:alarm.cancel()


def test_watchdog_signals_group_even_without_leader_object(monkeypatch):
    calls=[]
    monkeypatch.setattr('tools.foundation_kernel003_a001.os.killpg',lambda p,s:calls.append((p,s)))
    timers=arm_watchdog(43210,time.monotonic(),lambda *a,**k:None,.01,.02)
    for timer in timers:timer.join(timeout=1)
    assert calls==[(43210,signal.SIGTERM),(43210,signal.SIGKILL)]


def test_worker_refuses_unwatched_entry_before_torch_or_gpu(monkeypatch,tmp_path):
    monkeypatch.delenv('GENESIS_A001_PARENT_PID',raising=False)
    with pytest.raises(RuntimeError,match='watchdog parent'):worker(tmp_path,time.monotonic())


def test_mocked_worker_stops_and_flushes_after_first_import_phase_failure(monkeypatch,tmp_path):
    """Real worker control flow with CPU SDPA and a fake CUDA object, no driver."""
    import json
    import os
    import tools.foundation_kernel003_a001 as gate
    cuda=fake_cuda()
    cuda.init=lambda:None;cuda.reset_peak_memory_stats=lambda:None
    cuda.synchronize=lambda:None;cuda.is_initialized=lambda:True
    cuda.get_device_properties=lambda device:SimpleNamespace(name='MOCK SM89',uuid='MOCK',major=8,minor=9,total_memory=6*2**30)
    cuda.set_per_process_memory_fraction=lambda fraction:None
    monkeypatch.setattr(torch,'cuda',cuda)
    ones=torch.ones
    def cpu_ones(*args,**kwargs):
        if kwargs.get('device')=='cuda':kwargs['device']='cpu'
        return ones(*args,**kwargs)
    monkeypatch.setattr(torch,'ones',cpu_ones)
    monkeypatch.setattr(gate,'native_queries',lambda:{'MOCK_ONLY':True})
    monkeypatch.setenv('GENESIS_A001_PARENT_PID',str(os.getppid()))
    monkeypatch.setattr(gate.os,'getpgrp',lambda:os.getpid())
    def fail():raise RuntimeError('injected pre-import failure')
    monkeypatch.setattr(gate,'dependencies',fail)
    assert worker(tmp_path,time.monotonic())==2
    summary=json.loads((tmp_path/'WORKER_SUMMARY.json').read_text())
    assert summary['OVERALL_KERNEL_GATE']=='NO-GO'
    assert summary['CUDA_EXECUTION']=='PASS' # simulated CPU control flow only
    assert summary['FLA_IMPORT']=='FAIL' and summary['CHUNK_KERNEL']=='NOT_TESTED'
    assert summary['first_error']['message']=='injected pre-import failure'
    events=[json.loads(line) for line in (tmp_path/'events.jsonl').read_text().splitlines()]
    assert events[-2]['where']=='final_observation'
    assert not any(x['stage']=='operator_begin' for x in events)


def test_cli_parses_and_help_never_imports_gpu_packages():
    script=Path(__file__).parents[1]/'tools/foundation_kernel003_a001.py'
    result=subprocess.run([sys.executable,str(script),'--help'],capture_output=True,text=True,timeout=3)
    assert result.returncode==0 and 'preflight' in result.stdout
