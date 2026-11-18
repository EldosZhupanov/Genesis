"""Independent600s hard watchdog. Standard library only; never imports CUDA."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[1]


def deadline_alarms(child,budget,lead,watch,started):
    """Independent timers still fire if telemetry/pipe operations are blocked."""
    def send(sig,key):
        if child.poll() is None:
            try:os.killpg(child.pid,sig)
            except ProcessLookupError:return
            watch[key]=True;watch[key+'_elapsed_s']=time.monotonic()-started
    term=threading.Timer(max(0,budget-lead),send,args=(signal.SIGTERM,'SIGTERM'))
    kill=threading.Timer(budget,send,args=(signal.SIGKILL,'SIGKILL'))
    term.daemon=kill.daemon=True;term.start();kill.start()
    return term,kill


def main(output:Path,deps:Path,budget=600):
    if not 30<budget<=600:raise ValueError('Budget must be >30 and <=600 seconds')
    source_dirty=bool(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT))
    output.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy()
    env.update(PYTHONUNBUFFERED='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
               FLA_DISABLE_BACKEND_DISPATCH='1',FLA_TILELANG='0',FLA_GLUON='0',
               FLA_USE_TMA='0',FLA_USE_FAST_OPS='0',TRITON_F32_DEFAULT='ieee',
               TRITON_CACHE_DIR=str(deps/'triton_gate001_cache'))
    paths=['src/genesis/foundation.py','src/genesis/foundation_gdn.py',
           'tools/foundation_gate_gpu.py','tools/foundation_gate_watch.py',
           'tools/prepare_foundation_deps.py','experiments/FOUNDATION-ENGINEERING-001/PROTOCOL.md',
           'experiments/FOUNDATION-ENGINEERING-001/DEPENDENCIES_INTAKE.json',
           'experiments/FOUNDATION-ENGINEERING-001/CONFIG.json']
    meta={'experiment':'FOUNDATION_ENGINEERING_GATE001','git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip(),
          'git_dirty':source_dirty,
          'source_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
          'command':sys.argv,'seeds':[12001,12002,12003,12004,12005],'timeout_seconds':budget,
          'env':{k:env[k] for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','FLA_DISABLE_BACKEND_DISPATCH','FLA_TILELANG','FLA_GLUON','FLA_USE_TMA','FLA_USE_FAST_OPS','TRITON_F32_DEFAULT','TRITON_CACHE_DIR']},
          'started_UTC':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    (output/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    started=time.monotonic();watch={'budget_s':budget,'started_monotonic':started,'SIGTERM':False,'SIGKILL':False}
    with (output/'stderr.log').open('w') as errors,(output/'stdout.log').open('w') as raw:
        command=[sys.executable,str(ROOT/'tools/foundation_gate_gpu.py'),'--output',str(output),'--deps',str(deps),'--started',str(started),'--budget-s',str(budget)]
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=errors,text=True,start_new_session=True)
        alarms=deadline_alarms(child,max(.01,budget-(time.monotonic()-started)),10,watch,started)
        def copy_stdout():
            for line in child.stdout:
                raw.write(line);raw.flush();print(line.rstrip(),flush=True)
        reader=threading.Thread(target=copy_stdout,daemon=True);reader.start()
        telemetry=output/'telemetry.jsonl';last_sample=-10
        while child.poll() is None:
            elapsed=time.monotonic()-started
            if elapsed-last_sample>=10:
                fields='timestamp,name,temperature.gpu,clocks.sm,clocks.mem,memory.used,memory.free,power.draw'
                try:
                    report=subprocess.run(['nvidia-smi','--query-gpu='+fields,'--format=csv,noheader'],capture_output=True,text=True,timeout=2)
                    with telemetry.open('a') as f:f.write(json.dumps({'elapsed_s':elapsed,'returncode':report.returncode,'fields':fields,'csv':report.stdout.strip(),'stderr':report.stderr.strip()})+'\n')
                except Exception as e:
                    with telemetry.open('a') as f:f.write(json.dumps({'elapsed_s':elapsed,'error':str(e)})+'\n')
                last_sample=elapsed
            time.sleep(.1)
        child.wait(timeout=10);reader.join(timeout=2)
        for alarm in alarms:alarm.cancel()
    watch.update(exit_code=child.returncode,elapsed_s=time.monotonic()-started)
    (output/'WATCHDOG.json').write_text(json.dumps(watch,indent=2)+'\n')
    if not (output/'SUMMARY.json').exists():
        (output/'SUMMARY.json').write_text(json.dumps({'status':'INCOMPLETE','engineering':'NO-GO','backend':'UNKNOWN','errors':['Workerterminatedbeforefinalflush;seejournal,stderr,watchdog']},indent=2)+'\n')
    print(json.dumps({'watchdog':watch}),flush=True)
    return child.returncode if child.returncode>=0 else 2


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--deps',type=Path,required=True);p.add_argument('--budget-s',type=float,default=600);a=p.parse_args()
    raise SystemExit(main(a.output.resolve(),a.deps.resolve(),a.budget_s))
