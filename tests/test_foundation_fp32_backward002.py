"""CPU mock qualification: never runs NVIDIA, CUDA, FLA or Triton."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest
from tools import foundation_fp32_backward002 as g


def sup(tmp_path,**kw):return g.Supervisor(tmp_path/'run',**dict(budget=3,work=1.5,cleanup=2.2,**kw))
def py(code):return [sys.executable,'-c',code]


def stub_nvidia(monkeypatch,code):
    real=os.execvpe
    def fake(file,argv,env):
        if file==g.SMI:return real(sys.executable,py(code),env)
        return real(file,argv,env)
    monkeypatch.setattr(g.os,'execvpe',fake)


def passing_worker():
    x=g.base.initial_status();x.update(FP32_BACKWARD='PASS',GRADIENTS='PASS',MEMORY='PASS',STEADY_TIMING='PASS',FP32_GATE='GO');return x


def test_config_and_import():
    cfg=g.settings();assert cfg['cases']==['fp32_T64_unit_nonzero','fp32_T64_negative_nonzero']
    assert cfg['max_additional_allocated_bytes']==512*2**20 and cfg['budget_s']==300
    p=subprocess.run(py('import sys;from tools import foundation_fp32_backward002;assert not any(x in sys.modules for x in ("torch","fla","triton"))'),capture_output=True,text=True,cwd=g.ROOT)
    assert p.returncode==0,p.stderr


@pytest.mark.parametrize('code,status',[
    ('print("VALID",flush=True)','PASS'),
    ('import time;print("VALID",flush=True);time.sleep(.12)','PASS'),
    ('import time;print("VALID",flush=True);time.sleep(4)','ERROR'),
    ('import os,time;os.write(1,b"VALID");os.write(2,b"ERR");time.sleep(4)','ERROR'),
    ('import os;os.write(2,b"ERR");raise SystemExit(7)','ERROR')])
def test_telemetry_success_late_exit_timeout_stdout_preserved(tmp_path,monkeypatch,code,status):
    stub_nvidia(monkeypatch,code);s=sup(tmp_path)
    try:
        s.execute(py('print("CUDAstub")'),'worker',worker=True)
        r=s.telemetry('unused','cpu',timeout=.3)
        assert r['status']==status and not s.owned and s.first_error is None
        if 'VALID' in code:assert r['stdout'].strip()=='VALID'
        if 'ERR' in code:assert r['stderr']=='ERR'
        if status=='ERROR':assert r['error']['traceback'].startswith('Traceback')
        result=g.reconcile(passing_worker(),[dict(stage='cuda_intake_verified')],s.first_error,.5,[],s.telemetry_records)
        assert result['FP32_GATE']=='GO' and result['GRADIENTS']=='PASS'
        events=[json.loads(x) for x in (s.output/'parent.jsonl').read_text().splitlines()]
        assert next(x for x in events if x['event']=='spawn')['name']=='worker'
    finally:s.finish()


def test_delayed_parent_observation_is_only_telemetry_error(tmp_path,monkeypatch):
    stub_nvidia(monkeypatch,'print("READY",flush=True)');s=sup(tmp_path)
    try:
        s.execute(py('pass'),'worker',worker=True)
        r=s.telemetry('unused','delayed',timeout=.2,parent_delay=.5)
        assert r['status']=='ERROR' and r['stdout'].strip()=='READY'
        assert s.first_error is None and not s.owned
    finally:s.finish()


def test_global_deadline_not_masked_by_telemetry_mode(tmp_path):
    s=sup(tmp_path)
    try:
        s.telemetry_active=True;s.final_end=time.monotonic()-.01
        s.fail(TimeoutError('GLOBAL'))
        assert s.first_error['message']=='GLOBAL'
    finally:s.telemetry_active=False;s.finish()


def test_actual_absolute_work_timeout_kills_only_owned(tmp_path):
    unrelated=subprocess.Popen(py('import time;time.sleep(5)'),start_new_session=True)
    s=g.Supervisor(tmp_path/'run',budget=.8,work=.15,cleanup=.6);t=time.monotonic()
    try:
        with pytest.raises(TimeoutError):s.execute(py('import time;time.sleep(5)'),'worker',worker=True)
        assert s.first_error['type']=='TimeoutError' and unrelated.poll() is None and not s.owned
    finally:s.finish();os.killpg(unrelated.pid,signal.SIGKILL);unrelated.wait()
    assert time.monotonic()-t<.8


def test_telemetry_cleanup_failure_is_primary(tmp_path,monkeypatch):
    stub_nvidia(monkeypatch,'print("OK")');s=sup(tmp_path);real=s.cleanup_pid
    def cleanup_error(pid,deadline=None):real(pid,deadline);raise RuntimeError('CPU cleanup injected')
    monkeypatch.setattr(s,'cleanup_pid',cleanup_error)
    try:
        s.telemetry('unused','cleanup',timeout=.3)
        assert s.cleanup_errors and s.first_error is not None
        result=g.reconcile(passing_worker(),[dict(stage='cuda_intake_verified')],s.first_error,.5,s.cleanup_errors,s.telemetry_records)
        assert result['FP32_GATE']=='PARTIAL' and result['GRADIENTS']=='PASS'
    finally:monkeypatch.setattr(s,'cleanup_pid',real);s.finish()


def test_primary_error_preserved_when_telemetry_times_out(tmp_path,monkeypatch):
    stub_nvidia(monkeypatch,'import time;time.sleep(4)');s=sup(tmp_path)
    try:
        s.fail(ValueError('PRIMARY_NUMERICAL'));first=s.first_error.copy()
        s.telemetry('unused','failure',timeout=.2)
        assert s.first_error==first
        w=passing_worker();w.update(GRADIENTS='FAIL',FP32_GATE='NO-GO')
        r=g.reconcile(w,[dict(stage='cuda_intake_verified')],s.first_error,.5,[],s.telemetry_records)
        assert r['FP32_GATE']=='NO-GO' and r['GRADIENTS']=='FAIL'
    finally:s.finish()


def test_missing_telemetry_does_not_invalidate_numerical_pass():
    r=g.reconcile(passing_worker(),[dict(stage='cuda_intake_verified')],None,20,[],[dict(kind='x',status='ERROR')])
    assert r['FP32_GATE']=='GO' and r['TELEMETRY_COMPLETENESS']=='UNAVAILABLE' and r['OVERALL_PRIMITIVE_GATE']=='PARTIAL'


def test_native_intake_validation_and_fail_status():
    cfg=g.settings();native={k:dict(version_status=0,memory_status=0,version_api_integer=13000,free_bytes=5*2**30,total_bytes=6*2**30) for k in ('driver','runtime')}
    r=dict(uuid=cfg['expected_gpu_uuid'],capability=[8,9],name='RTX4050',torch_free_bytes=5*2**30,torch_total_bytes=6*2**30,allocated=0,native=native)
    g.validate_intake(r,cfg)
    bad=dict(r,uuid='WRONG')
    with pytest.raises(RuntimeError):g.validate_intake(bad,cfg)
    bad=dict(r,torch_free_bytes=1)
    with pytest.raises(MemoryError):g.validate_intake(bad,cfg)
    native['runtime']['memory_status']=1
    with pytest.raises(RuntimeError):g.validate_intake(r,cfg)
    result=g.derive_status(None,[dict(stage='error',phase='CUDA_INTAKE',type='RuntimeError')])
    assert result['CUDA_INTAKE']=='FAIL'
