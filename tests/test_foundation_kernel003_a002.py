"""Explicit CPU-only qualification, no CUDA/FLA/Triton import/query."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest
from tools import foundation_kernel003_a002 as a


def py(code):return [sys.executable,'-c',code]

def sup(tmp_path,**kw):return a.Supervisor(tmp_path/'run',**dict(budget=2,work=1.0,cleanup=1.6,**kw))

def test_config_and_import():
    c=a.settings();assert c['external_query_timeout_s']==3
    assert 'torch' not in sys.modules and 'fla' not in sys.modules


def test_timeout_before_worker_and_no_retry(tmp_path):
    s=sup(tmp_path)
    try:
        with pytest.raises(TimeoutError):s.execute(py('import time;time.sleep(4)'),'query',timeout=.2)
        with pytest.raises(RuntimeError):s.execute(py('pass'),'worker',worker=True)
        assert not s.worker_started and s.counter==1 and not s.owned
    finally:assert s.finish()<2


def test_success_then_single_worker(tmp_path):
    s=sup(tmp_path)
    try:
        s.execute(py('print("observation")'),'query',timeout=.5)
        s.execute(py('print("worker")'),'worker',worker=True)
        with pytest.raises(RuntimeError):s.execute(py('pass'),'worker2',worker=True)
        assert s.counter==2
    finally:s.finish()


@pytest.mark.parametrize('delay_at',['parent','child'])
def test_creation_delays_inside_absolute_watchdog(tmp_path,delay_at):
    s=a.Supervisor(tmp_path/'run',budget=.8,work=.15,cleanup=.6)
    before=time.monotonic()
    try:
        with pytest.raises(TimeoutError):
            s.execute(py('import time;time.sleep(4)'),'creation',timeout=3,
                      parent_delay=1 if delay_at=='parent' else 0,
                      child_delay=1 if delay_at=='child' else 0)
        assert not s.owned
    finally:
        elapsed=s.finish()
    assert elapsed<.8 and time.monotonic()-before<.8


def test_pending_alarm_during_registration(tmp_path,monkeypatch):
    s=sup(tmp_path);real=os.fork
    def pending():
        pid=real()
        if pid:os.kill(os.getpid(),signal.SIGALRM)
        return pid
    monkeypatch.setattr(a.os,'fork',pending)
    try:
        with pytest.raises(TimeoutError):s.execute(py('import time;time.sleep(4)'),'pending')
        assert not s.owned
    finally:s.finish()


@pytest.mark.parametrize('action',['raise SystemExit(7)','import time;time.sleep(4)'])
def test_partial_output_error_preserved(tmp_path,action):
    s=sup(tmp_path)
    try:
        with pytest.raises((RuntimeError,TimeoutError)):
            s.execute(py('import sys;print("OUT",flush=True);print("ERR",file=sys.stderr,flush=True);'+action),'query',timeout=.25)
        assert (s.output/'001_query.stdout').read_text()=='OUT\n'
        assert (s.output/'001_query.stderr').read_text()=='ERR\n'
    finally:s.finish()


def test_owned_descendants_only(tmp_path):
    unrelated=subprocess.Popen(py('import time;time.sleep(5)'),start_new_session=True)
    marker=tmp_path/'pid';s=sup(tmp_path)
    try:
        cmd='import subprocess,sys,time;p=subprocess.Popen([sys.executable,"-c","import time;time.sleep(5)"]);'+f'open({str(marker)!r},"w").write(str(p.pid));time.sleep(4)'
        with pytest.raises(TimeoutError):s.execute(py(cmd),'query',timeout=.3)
        assert unrelated.poll() is None
        p=Path('/proc')/marker.read_text()/'stat'
        assert not p.exists() or p.read_text().split()[2]=='Z'
    finally:
        s.finish();os.killpg(unrelated.pid,signal.SIGKILL);unrelated.wait()


def test_first_error_survives_cleanup_error(tmp_path,monkeypatch):
    s=sup(tmp_path);real=s.cleanup_pid
    def fail(pid,deadline=None):real(pid,deadline);raise RuntimeError('cleanup fault')
    monkeypatch.setattr(s,'cleanup_pid',fail)
    try:
        with pytest.raises(TimeoutError):s.execute(py('import time;time.sleep(4)'),'query',timeout=.15)
        assert s.first_error['type']=='TimeoutError' and s.cleanup_errors
    finally:s.finish()


def test_reconciliation_priority():
    w={k:'PASS' for k in a.KEYS};w['OVERALL_KERNEL_GATE']='GO'
    assert a.reconcile(w,None,2)['OVERALL_KERNEL_GATE']=='GO'
    assert a.reconcile(w,{'type':'TimeoutError'},2)['OVERALL_KERNEL_GATE']=='PARTIAL'
    assert a.reconcile(None,{'type':'ExternalError'},2)['OVERALL_KERNEL_GATE']=='PARTIAL'
    w['CHUNK_KERNEL']='FAIL';w['OVERALL_KERNEL_GATE']='NO-GO'
    assert a.reconcile(w,{'type':'TimeoutError'},2)['OVERALL_KERNEL_GATE']=='NO-GO'


def test_exec_error_logs_and_stops(tmp_path):
    s=sup(tmp_path)
    try:
        with pytest.raises(RuntimeError):s.execute(['/definitely/missing/a002'],'missing',timeout=.5)
        assert 'FileNotFoundError' in (s.output/'001_missing.stderr').read_text()
        assert s.closed
    finally:s.finish()


@pytest.mark.parametrize('phase',['finish','summary'])
def test_terminal_hard_deadline_during_finalization(tmp_path,phase):
    path=tmp_path/'subrun'
    code=("import time;from pathlib import Path;from tools.foundation_kernel003_a002 import Supervisor;"
          f"s=Supervisor(Path({str(path)!r}),budget=.4,work=.1,cleanup=.2);" +
          ("s.log=lambda *a,**k:time.sleep(2);s.finish(restore=False)" if phase=='finish'
           else "s.finish(restore=False);time.sleep(2)"))
    start=time.monotonic()
    result=subprocess.run(py(code),cwd=a.ROOT,capture_output=True,timeout=2)
    assert result.returncode==124,(result.stdout,result.stderr)
    assert 'HARD_DEADLINE' in (path/'HARD_DEADLINE.jsonl').read_text()
    assert time.monotonic()-start<1


def test_finish_elapsed_includes_logging(tmp_path,monkeypatch):
    s=sup(tmp_path);real=s.log
    def slow(*args,**kw):time.sleep(.05);real(*args,**kw)
    monkeypatch.setattr(s,'log',slow)
    assert s.finish()>=.05


def test_durable_result_snapshot(tmp_path):
    path=tmp_path/'summary.json'
    a.write(path,{'status':'PARTIAL'})
    assert json.loads(path.read_text())=={'status':'PARTIAL'}
    assert not path.with_name(path.name+'.pending').exists()
    a.write(path,{'status':'NO-GO'})
    assert json.loads(path.read_text())['status']=='NO-GO'


def test_final_observations_after_worker_cleanup_deadline(tmp_path,monkeypatch):
    s=a.Supervisor(tmp_path/'run',budget=1,work=.1,cleanup=.2)
    real=os.execvpe
    def fake_nv(file,argv,env):return real(sys.executable,py('print("NV mock")'),env)
    monkeypatch.setattr(a.os,'execvpe',fake_nv)
    try:
        s.closed=True
        s.cleanup_end=s.started-.1 # emulate entering final observations after288s
        for _ in range(2):
            data=s.execute(['/usr/lib/wsl/lib/nvidia-smi'],'after',timeout=.2,final=True)
            assert 'NV mock' in data['stdout']
        assert not s.owned
    finally:s.finish()


def test_full_query_allowance_includes_output_read(tmp_path,monkeypatch):
    s=sup(tmp_path);real=Path.read_text
    def slow(path,*args,**kwargs):
        if path.suffix=='.stdout':time.sleep(1)
        return real(path,*args,**kwargs)
    monkeypatch.setattr(Path,'read_text',slow)
    try:
        begin=time.monotonic()
        with pytest.raises(TimeoutError):s.execute(py('print("ok")'),'query',timeout=.2)
        assert s.closed and time.monotonic()-begin<.5
    finally:s.finish()


def test_hard_deadline_kills_owned_child_only(tmp_path):
    unrelated=subprocess.Popen(py('import time;time.sleep(5)'),start_new_session=True)
    path=tmp_path/'hard_owned';marker=tmp_path/'child.pid'
    child_code=f'import os,time;open({str(marker)!r},"w").write(str(os.getpid()));time.sleep(5)'
    script=("import time,sys;from pathlib import Path;from tools.foundation_kernel003_a002 import Supervisor;"
            f"s=Supervisor(Path({str(path)!r}),budget=.5,work=.4,cleanup=.45);"
            "s.cleanup_pid=lambda *a:time.sleep(2)\n"
            f"try:s.execute([sys.executable,'-c',{child_code!r}],'owned')\n"
            "finally:s.finish(restore=False)")
    try:
        result=subprocess.run(py(script),cwd=a.ROOT,capture_output=True,timeout=2)
        assert result.returncode==124,(result.stdout,result.stderr)
        assert unrelated.poll() is None
        p=Path('/proc')/marker.read_text()/'stat'
        # Give the delivered SIGKILL a bounded scheduling interval.
        for _ in range(20):
            if not p.exists() or p.read_text().split()[2]=='Z':break
            time.sleep(.005)
        assert not p.exists() or p.read_text().split()[2]=='Z'
        assert 'HARD_DEADLINE' in (path/'HARD_DEADLINE.jsonl').read_text()
    finally:
        os.killpg(unrelated.pid,signal.SIGKILL);unrelated.wait()


def test_pending_alarm_after_reap_has_no_stale_pid(tmp_path,monkeypatch):
    s=sup(tmp_path);real=os.waitpid
    def pending(pid,flags):
        got,status=real(pid,flags)
        if got:os.kill(os.getpid(),signal.SIGALRM)
        return got,status
    monkeypatch.setattr(a.os,'waitpid',pending)
    try:
        s.execute(py('pass'),'reap',timeout=.5)
        assert not s.owned
        assert s.closed and s.cleanup_errors
    finally:s.finish()
