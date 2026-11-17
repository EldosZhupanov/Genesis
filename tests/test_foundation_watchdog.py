"""Real CPU child-process kill controls; no torch/CUDA or optimization."""
import signal
import subprocess
import sys
import time

from tools.foundation_gate_watch import deadline_alarms


def test_independent_hard_deadline_kills_uncooperative_child():
    child=subprocess.Popen([sys.executable,'-c',
        'import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);print("READY",flush=True);time.sleep(30)'],
        stdout=subprocess.PIPE,text=True,start_new_session=True)
    assert child.stdout.readline().strip()=='READY'
    started=time.monotonic();watch={}
    alarms=deadline_alarms(child,.4,.2,watch,started)
    try:
        child.wait(timeout=2)
        assert child.returncode==-signal.SIGKILL
        assert watch['SIGTERM'] and watch['SIGKILL']
        assert .35<=watch['SIGKILL_elapsed_s']<1.0
    finally:
        for alarm in alarms:alarm.cancel()
        if child.poll() is None:child.kill();child.wait()
