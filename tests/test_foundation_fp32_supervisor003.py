"""Run alone in a fresh stdlib-only pytest process: no Torch/CUDA imports."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import pytest
from tools import foundation_fp32_backward003 as g


def py(code):return [sys.executable,'-B','-c',code]
def sup(tmp_path,**kw):return g.Supervisor(tmp_path/'run',**dict(budget=3,work=1.5,cleanup=2.3,**kw))


def test_stdlib_only_parent_import():
    p=subprocess.run(py('from tools import foundation_fp32_backward003 as g;import sys;assert not any(k in sys.modules for k in ("torch","fla","triton"));g.require_single_thread()'),capture_output=True,text=True)
    assert p.returncode==0,p.stderr


def test_pending_alarm_reap_retires_owned_before_delivery(tmp_path,monkeypatch):
    s=sup(tmp_path);real=os.waitpid;reaped=[];signals=[];kill=os.kill;killpg=os.killpg
    def pending(pid,flags):
        got,status=real(pid,flags)
        if got:
            reaped.append(got);kill(os.getpid(),signal.SIGALRM);time.sleep(.02)
        return got,status
    def observed_kill(pid,sig):
        assert pid not in reaped;signals.append(pid);return kill(pid,sig)
    def observed_group(pid,sig):
        assert pid not in reaped;signals.append(pid);return killpg(pid,sig)
    monkeypatch.setattr(os,'waitpid',pending);monkeypatch.setattr(os,'kill',observed_kill);monkeypatch.setattr(os,'killpg',observed_group)
    try:
        s.execute(py('pass'),'worker',worker=True)
        assert reaped and not s.owned and s.closed
        assert s.cleanup_errors # injected alarm is recorded, not ignored
    finally:s.finish()


def test_multithread_native_parent_refused_before_creation(tmp_path):
    ready=threading.Event();done=threading.Event()
    t=threading.Thread(target=lambda:(ready.set(),done.wait()));t.start();ready.wait()
    try:
        with pytest.raises(RuntimeError,match='SINGLE_THREAD_REQUIRED'):sup(tmp_path)
        assert not (tmp_path/'run').exists()
    finally:done.set();t.join()


def test_thread_created_after_init_refused_before_fork(tmp_path):
    s=sup(tmp_path);ready=threading.Event();done=threading.Event()
    t=threading.Thread(target=lambda:(ready.set(),done.wait()));t.start();ready.wait()
    try:
        with pytest.raises(RuntimeError,match='SINGLE_THREAD_REQUIRED'):s.execute(py('pass'),'worker',worker=True)
        assert not s.owned and s.counter==0
    finally:done.set();t.join();s.finish()


@pytest.mark.parametrize('leader_exits',[True,False])
def test_descendant_settlement_and_unrelated_survival(tmp_path,leader_exits):
    unrelated=subprocess.Popen(py('import time;time.sleep(10)'),start_new_session=True)
    s=sup(tmp_path);marker=tmp_path/'descendant'
    script='import subprocess,sys,time;p=subprocess.Popen([sys.executable,"-c","import time;time.sleep(10)"]);'+f'open({str(marker)!r},"w").write(str(p.pid));'+('' if leader_exits else 'time.sleep(10)')
    try:
        if leader_exits:s.execute(py(script),'worker',worker=True)
        else:
            with pytest.raises(TimeoutError):s.execute(py(script),'worker',worker=True,timeout=.3)
        child=int(marker.read_text());stat=Path('/proc')/str(child)/'stat'
        assert not stat.exists() or stat.read_text().rsplit(')',1)[1].split()[0] in ('Z','X')
        assert unrelated.poll() is None and not s.owned and not s.cleanup_errors
    finally:s.finish();os.killpg(unrelated.pid,signal.SIGKILL);unrelated.wait()


@pytest.mark.parametrize('delay,code,expected',[(0,'print("READY",flush=True)','PASS'),(0,'import time;print("READY",flush=True);time.sleep(5)','ERROR'),(.5,'print("READY",flush=True)','ERROR')])
def test_telemetry_late_readable_stdout_is_nonblocking(tmp_path,monkeypatch,delay,code,expected):
    real=os.execvpe
    def fake(file,argv,env):return real(sys.executable,py(code),env) if file==g.prior.SMI else real(file,argv,env)
    monkeypatch.setattr(os,'execvpe',fake);s=sup(tmp_path)
    try:
        s.execute(py('pass'),'worker',worker=True)
        result=s.telemetry('unused','mock',timeout=.25,parent_delay=delay)
        assert result['status']==expected and result['stdout'].strip()=='READY'
        assert not s.owned and s.first_error is None
    finally:s.finish()


def test_absolute_deadline_includes_cleanup_and_foreign_survives(tmp_path):
    unrelated=subprocess.Popen(py('import time;time.sleep(10)'),start_new_session=True)
    s=g.Supervisor(tmp_path/'run',budget=.8,work=.15,cleanup=.6);t=time.monotonic()
    try:
        with pytest.raises(TimeoutError):s.execute(py('import time;time.sleep(10)'),'worker',worker=True)
        assert s.first_error['type']=='TimeoutError' and unrelated.poll() is None and not s.owned
        assert not s.cleanup_errors
    finally:s.finish();os.killpg(unrelated.pid,signal.SIGKILL);unrelated.wait()
    assert time.monotonic()-t<.8


def test_absolute_origin_includes_prefix_and_startup_reserve(tmp_path):
    origin=time.monotonic()-.2
    s=g.Supervisor(tmp_path/'origin',budget=2,work=1,cleanup=1.5,campaign_started=origin)
    try:
        assert abs(s.work_end-(origin+1))<.01
        assert s.hard_end<origin+2-.25+.01
    finally:s.finish()
