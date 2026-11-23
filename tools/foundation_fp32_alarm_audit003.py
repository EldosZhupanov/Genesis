"""CPU-only executable counterexample for the historical alarm/ownership race."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from tools import foundation_fp32_backward003 as new


def case(kind,multithread,output):
    cls={'a002':new.base.prior.Supervisor,'001':new.base.Supervisor,'003':new.Supervisor}[kind]
    done=threading.Event();ready=threading.Event();thread=None
    if multithread:
        thread=threading.Thread(target=lambda:(ready.set(),done.wait()));thread.start();ready.wait()
    result=dict(kind=kind,multithread=multithread,scope='CPU reproduction, no CUDA; controlled own processes only')
    s=None;real=os.waitpid;reaped=[]
    def pending(pid,flags):
        got,status=real(pid,flags)
        if got:
            reaped.append(got);os.kill(os.getpid(),signal.SIGALRM);time.sleep(.02)
        return got,status
    try:
        try:s=cls(output,budget=3,work=1.5,cleanup=2.3)
        except RuntimeError as error:
            if kind!='003' or not multithread:raise
            result.update(status='REFUSED_BEFORE_FORK',error=str(error));return result
        os.waitpid=pending
        s.execute([sys.executable,'-B','-c','pass'],'worker',worker=True)
        stale=sorted(s.owned);assert set(stale)<=set(reaped)
        result.update(status='STALE_REAPED_OWNERSHIP' if stale else 'NO_STALE_OWNERSHIP',reaped=reaped,
                      stale_owned=stale,first_error=s.first_error,cleanup_errors=s.cleanup_errors)
        # Test-only safety: these exact IDs were already reaped by OUR waitpid.
        # Retire from this ephemeral old replica before finish can signal them.
        # No production source/registry/cache is edited by this CPU audit.
        for pid in stale:s.owned.remove(pid)
    finally:
        os.waitpid=real
        if s:s.finish()
        if thread:done.set();thread.join()
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--case',choices=['a002','001','003']);p.add_argument('--multi',action='store_true');a=p.parse_args()
    if a.case:print(json.dumps(case(a.case,a.multi,a.output),indent=2));return
    a.output.mkdir(exist_ok=False);results=[]
    for kind in ('a002','001','003'):
        for multi in (False,True):
            path=a.output/(kind+('_multi' if multi else '_single'))
            cmd=[sys.executable,'-B','-m','tools.foundation_fp32_alarm_audit003',str(path),'--case',kind]+(['--multi'] if multi else [])
            r=subprocess.run(cmd,capture_output=True,text=True,timeout=5)
            (a.output/(path.name+'.stdout')).write_text(r.stdout);(a.output/(path.name+'.stderr')).write_text(r.stderr)
            assert r.returncode==0,(kind,multi,r.stdout,r.stderr)
            results.append(json.loads(r.stdout))
    assert [x['status'] for x in results]==['NO_STALE_OWNERSHIP','STALE_REAPED_OWNERSHIP','NO_STALE_OWNERSHIP','STALE_REAPED_OWNERSHIP','NO_STALE_OWNERSHIP','REFUSED_BEFORE_FORK']
    result=dict(status='PASS_RISK_REPRODUCED_AND_NEW_GUARD_VERIFIED',results=results,
        scope='Single-thread precondition is binding; no claim of multithread-safe fork or cleanup of setsid-escaped descendants')
    (a.output/'SUMMARY.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
