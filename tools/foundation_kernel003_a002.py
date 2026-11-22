"""A002: stdlib fork/exec supervisor, unchanged frozen A001 GPU computation.

No Torch/FLA/Triton import except inside the explicitly owned GPU worker.
Linux/WSL main-thread entrypoint; no threads exist at fork in this supervisor.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from tools import foundation_kernel003_a001 as old
from tools.foundation_kernel003 import sha,verify_wheels
AMEND=ROOT/'experiments/FOUNDATION-KERNEL-003/amendments/A002'
KEYS=(*old.KEYS,'MEMORY_BUDGET')


def write(path,data):
    """Atomic fsynced A002 result snapshot; interrupted .pending is retained."""
    path=Path(path);pending=path.with_name(path.name+'.pending')
    with pending.open('x') as f:
        json.dump(data,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(pending,path)
    fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def settings():
    cfg=json.loads((AMEND/'CONFIG.json').read_text())
    original=json.loads((AMEND.parent/'A001/CONFIG.json').read_text())
    check=dict(cfg)
    assert check.pop('external_query_timeout_s')==3
    assert check.pop('experiment')=='FOUNDATION-KERNEL-003-A002'
    original.pop('experiment')
    if check!=original:raise ValueError('Unauthorized A002 configuration change')
    old.contract(cfg)
    return cfg


def reconcile(worker,error,elapsed,cleanup_errors=()):
    result=dict(worker or {k:'NOT_TESTED' for k in KEYS})
    # Existing scientific failure dominates any later supervisor/observation error.
    if result.get('OVERALL_KERNEL_GATE')=='NO-GO' or any(result.get(k)=='FAIL' for k in KEYS):
        result['OVERALL_KERNEL_GATE']='NO-GO'
    elif error or cleanup_errors or elapsed>=300 or not worker:
        result['OVERALL_KERNEL_GATE']='PARTIAL'
    elif all(result.get(k)=='PASS' for k in KEYS) and result.get('OVERALL_KERNEL_GATE')=='GO':
        result['OVERALL_KERNEL_GATE']='GO'
    else:result['OVERALL_KERNEL_GATE']='PARTIAL'
    if error:result['parent_first_error']=error
    result['parent_elapsed_s']=elapsed
    result['cleanup_errors']=list(cleanup_errors)
    return result


class Supervisor:
    def __init__(self,output,budget=300,work=280,cleanup=288):
        self.started=time.monotonic() # before observations or creation
        self.end=self.started+budget;self.hard_end=self.end-min(.05,budget*.05);self.final_end=self.end-min(2,budget*.02);self.work_end=self.started+work;self.cleanup_end=self.started+cleanup
        if not 0<work<cleanup<budget:raise ValueError('Deadline order')
        self.output=Path(output);self.output.mkdir(exist_ok=False)
        self.emergency_fd=os.open(self.output/'HARD_DEADLINE.jsonl',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        self.owned=set();self.deadlines=[self.work_end];self.closed=False
        self.first_error=None;self.cleanup_errors=[];self.counter=0;self.worker_started=False
        self.finalizing=False
        self.previous_handler=signal.signal(signal.SIGALRM,self.alarm)
        self.previous_timer=signal.getitimer(signal.ITIMER_REAL)
        if self.previous_timer[0]:
            signal.signal(signal.SIGALRM,self.previous_handler)
            raise RuntimeError('Refuse process with pre-existing real timer')
        self.arm()
        self.log('start',budget=budget,work=work,cleanup=cleanup)

    def log(self,event,**data):
        with (self.output/'parent.jsonl').open('a') as f:
            f.write(json.dumps(dict(event=event,monotonic=time.monotonic(),elapsed_s=time.monotonic()-self.started,**data))+'\n')
            f.flush();os.fsync(f.fileno())

    def alarm(self,*_):
        if time.monotonic()>=self.hard_end:
            # Terminal emergency path cannot be swallowed by broad exception
            # handling or resume final writes after the one-shot timer fires.
            for pid in self.owned:
                for kill in (os.killpg,os.kill):
                    try:kill(pid,signal.SIGKILL)
                    except OSError:pass
            try:os.write(self.emergency_fd,b'{"event":"HARD_DEADLINE","exit_code":124}\n')
            except OSError:pass
            os._exit(124)
        raise TimeoutError('Absolute supervisor/observation deadline')

    def arm(self):
        end=min(self.hard_end,self.cleanup_end if self.closed and not self.finalizing else min(self.deadlines))
        if end<=time.monotonic():end=self.hard_end # failed phase cannot resume; keep terminal guard
        signal.setitimer(signal.ITIMER_REAL,max(.000001,end-time.monotonic()))

    @contextmanager
    def limit(self,end):
        self.deadlines.append(end);self.arm()
        try:yield
        except BaseException as error:self.fail(error);raise
        finally:self.deadlines.pop();self.arm()

    def fail(self,error):
        if self.first_error is None:
            self.first_error=dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc())
        self.closed=True

    def cleanup_pid(self,pid,deadline=None):
        deadline=self.cleanup_end if deadline is None else deadline
        if pid not in self.owned:raise RuntimeError('Unowned PID')
        # killpg handles descendants; kill(pid) handles the pre-setsid window.
        try:os.killpg(pid,signal.SIGTERM)
        except ProcessLookupError:pass
        try:os.kill(pid,signal.SIGTERM)
        except ProcessLookupError:pass
        try:os.killpg(pid,signal.SIGKILL)
        except ProcessLookupError:pass
        try:os.kill(pid,signal.SIGKILL)
        except ProcessLookupError:pass
        while True:
            # Keep reaping and registry retirement atomic with respect to the
            # watchdog; no already-reaped PID may remain signal-eligible.
            mask=signal.pthread_sigmask(signal.SIG_BLOCK,{signal.SIGALRM})
            try:
                try:got,status=os.waitpid(pid,os.WNOHANG)
                except ChildProcessError:got=pid;status=None
                if got:self.owned.remove(pid)
            finally:signal.pthread_sigmask(signal.SIG_SETMASK,mask)
            if got:return status
            if time.monotonic()>=deadline:raise TimeoutError('Owned-child reap deadline')
            time.sleep(.005)

    def execute(self,argv,name,timeout=None,env=None,monitor=None,worker=False,
                parent_delay=0,child_delay=0,final=False):
        """Test delays are CPU fault injections, never used by the GPU launcher."""
        if final and (worker or argv[0]!='/usr/lib/wsl/lib/nvidia-smi'):
            raise ValueError('Finalization permits NVIDIA observation only')
        if self.closed and not final:raise RuntimeError('No calls after first failure')
        base_end=self.final_end if final else self.work_end
        if time.monotonic()>=base_end:
            error=TimeoutError('Absolute work deadline before creation');self.fail(error);raise error
        if worker:
            if self.worker_started:raise RuntimeError('Single worker only')
            self.worker_started=True
        began=time.monotonic();end=min(base_end,began+timeout) if timeout else base_end
        saved_deadlines=self.deadlines
        if final:self.deadlines=[base_end]
        self.finalizing=final
        # Reserve observed cleanup time inside each complete query allowance.
        reap_end=end
        if timeout:end-=min(.1,timeout*.25)
        self.counter+=1;stem=f'{self.counter:03d}_{name}'
        pid=None;status=None
        try:
            with self.limit(end):
                out=os.open(self.output/(stem+'.stdout'),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
                try:err=os.open(self.output/(stem+'.stderr'),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
                except BaseException:os.close(out);raise
                try:
                    # No external executable startup/error-pipe wait occurs in
                    # this short kernel fork+registration critical section.
                    mask=signal.pthread_sigmask(signal.SIG_BLOCK,{signal.SIGALRM})
                    try:
                        pid=os.fork()
                        if pid:self.owned.add(pid)
                    finally:
                        if pid!=0:signal.pthread_sigmask(signal.SIG_SETMASK,mask)
                    if pid==0:
                        try:
                            signal.setitimer(signal.ITIMER_REAL,0)
                            signal.signal(signal.SIGALRM,signal.SIG_DFL)
                            signal.pthread_sigmask(signal.SIG_SETMASK,mask)
                            os.setsid();os.dup2(out,1);os.dup2(err,2)
                            os.close(out);os.close(err)
                            if child_delay:time.sleep(child_delay)
                            os.execvpe(argv[0],list(argv),env or dict(os.environ))
                        except BaseException:
                            os.write(2,traceback.format_exc().encode());os._exit(127)
                finally:
                    os.close(out);os.close(err)
                # Delay after registration reproduces slow parent startup while
                # SIGALRM remains armed; no unregistered Popen object exists.
                if parent_delay:time.sleep(parent_delay)
                self.log('spawn',name=name,pid=pid,argv=argv)
                last=time.monotonic()
                while True:
                    status=os.waitid(os.P_PID,pid,os.WEXITED|os.WNOHANG|os.WNOWAIT)
                    if status is not None:break
                    if monitor and time.monotonic()-last>=5:
                        monitor();last=time.monotonic()
                    time.sleep(.005)
                if time.monotonic()>=end:raise TimeoutError('Late command completion')
                # WNOWAIT pins the leader PID until group cleanup, preventing
                # PID reuse from turning cleanup into an unrelated signal.
                code=status.si_status if status.si_code==os.CLD_EXITED else -status.si_status
                self.log('exit',name=name,pid=pid,exit_code=code,elapsed_command_s=time.monotonic()-began)
                # Public worker failures are represented in its scientific
                # summary; parent preserves this and never silently retries.
                if code:raise RuntimeError(f'{name} exit {code}')
        except BaseException as error:
            self.fail(error);raise
        finally:
            # First error retained; cleanup errors cannot replace it.
            signal.setitimer(signal.ITIMER_REAL,0)
            if pid and pid in self.owned:
                try:
                    cleanup_deadline=min(reap_end,self.hard_end) if final else (min(reap_end,self.cleanup_end) if timeout else self.cleanup_end)
                    signal.setitimer(signal.ITIMER_REAL,max(.000001,min(cleanup_deadline,self.hard_end)-time.monotonic()))
                    self.cleanup_pid(pid,cleanup_deadline)
                except BaseException as error:
                    self.cleanup_errors.append(repr(error));self.fail(error)
            self.finalizing=final
            if not final:self.deadlines=saved_deadlines
            self.arm()
        try:
            with self.limit(reap_end):
                data=dict(stdout=(self.output/(stem+'.stdout')).read_text(errors='replace'),
                          stderr=(self.output/(stem+'.stderr')).read_text(errors='replace'))
                if time.monotonic()>=reap_end:raise TimeoutError('Late command output read')
                return data
        except BaseException as error:self.fail(error);raise

    def restore(self):
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,self.previous_handler)
        os.close(self.emergency_fd)

    def finish(self,restore=True):
        self.closed=True
        # Timer remains armed through cleanup and durable final log. In run(),
        # restore=False also retains the timer through WATCHDOG/SUMMARY writes.
        signal.setitimer(signal.ITIMER_REAL,max(.000001,self.hard_end-time.monotonic()))
        try:
            for pid in list(self.owned):
                try:self.cleanup_pid(pid)
                except BaseException as error:self.cleanup_errors.append(repr(error));self.fail(error)
            self.deadlines=[self.end];self.finalizing=True;self.arm()
            self.log('finish',owned_remaining=sorted(self.owned),cleanup_errors=self.cleanup_errors)
            return time.monotonic()-self.started
        finally:
            if restore:self.restore()


def preflight():
    cfg=settings();deps=verify_wheels()
    assert deps['installed_versions']==cfg['expected_versions']
    preserved=json.loads((AMEND/'PRESERVED_FILES.json').read_text())['sha256']
    for path,h in preserved.items():assert sha(ROOT/path)==h,path
    return dict(dependencies=deps,protected_files=len(preserved),memory_estimates=cfg['memory_estimates'],gpu_executed=False)


def run(output):
    cfg=settings();dependency=preflight()
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT):raise RuntimeError('Clean frozen Git required')
    review=json.loads((AMEND/'PRE_RUN_REVIEW.json').read_text())
    if review['status']!='PASS_PRE_RUN':raise RuntimeError('Review not approved')
    for p,h in review['source_sha256'].items():assert sha(ROOT/p)==h,p
    resultroot=ROOT/'results/foundation_kernel_003/A002'
    if output.exists():raise FileExistsError('No overwrite/resume')
    cache=Path('/home/eldos/.cache/genesis/foundation_kernel_003_deps/triton_kernel003_a002_run001')
    if cache.exists():raise FileExistsError('Fresh cache required')
    git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    with (resultroot/'CAMPAIGN_CLAIM.json').open('x') as f:
        json.dump(dict(pid=os.getpid(),output=str(output),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())),f);f.flush();os.fsync(f.fileno())
    s=Supervisor(output);summary=None
    env={**os.environ,**cfg['environment'],'TRITON_CACHE_DIR':str(cache),'PYTHONUNBUFFERED':'1','PYTHONDONTWRITEBYTECODE':'1','GENESIS_A001_PARENT_PID':str(os.getpid()),'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
    def external(stage,final=False):
        for name,fields in [('device','uuid,name,driver_version,memory.total,memory.used,memory.free'),('thermal','temperature.gpu,clocks.sm,clocks.mem,power.draw')]:
            data=s.execute(['/usr/lib/wsl/lib/nvidia-smi','--query-gpu='+fields,'--format=csv,noheader,nounits'],stage+'_'+name,timeout=3,final=final)
            s.log('external',stage=stage,kind=name,**data)
    try:
        write(output/'metadata.json',dict(experiment='FOUNDATION-KERNEL-003-A002',git_commit=git_commit,git_dirty=False,dependencies=dependency,source_sha256=review['source_sha256'],config=cfg,started_monotonic=s.started,command=sys.argv,environment={k:env[k] for k in (*cfg['environment'],'TRITON_CACHE_DIR','OMP_NUM_THREADS','MKL_NUM_THREADS')}))
        external('before')
        s.execute([sys.executable,__file__,'worker','--output',str(output),'--started',str(s.started)],'worker',env=env,monitor=lambda:external('during'),worker=True)
    except BaseException as error:
        s.fail(error)
    finally:
        try:external('after',final=True)
        except BaseException as error:
            s.fail(error)
            s.cleanup_errors.append('Final observation: '+repr(error))
        try:elapsed=s.finish(restore=False)
        except BaseException as error:
            s.fail(error);elapsed=time.monotonic()-s.started
        path=output/'WORKER_SUMMARY.json'
        if path.exists():
            try:summary=json.loads(path.read_text())
            except BaseException as error:s.fail(error)
        summary=reconcile(summary,s.first_error,elapsed,s.cleanup_errors)
        write(output/'WATCHDOG.json',dict(first_error=s.first_error,cleanup_errors=s.cleanup_errors,elapsed_s=elapsed,owned_remaining=sorted(s.owned)))
        summary['requires_parent_exit_zero_and_empty_hard_deadline_marker']=True
        write(output/'SUMMARY.json',summary)
        summary['parent_elapsed_s']=time.monotonic()-s.started
        write(output/'SUMMARY.json',summary)
    print(json.dumps(summary,indent=2),flush=True)
    s.restore()
    return 0 if summary['OVERALL_KERNEL_GATE']=='GO' else 2


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['preflight','run','worker']);p.add_argument('--output',type=Path);p.add_argument('--started',type=float);args=p.parse_args()
    if args.mode=='preflight':print(json.dumps(preflight(),indent=2));return 0
    if args.output is None:p.error('--output required')
    if args.mode=='run':return run(args.output.resolve())
    if args.started is None:p.error('--started required')
    old.settings=settings
    return old.worker(args.output.resolve(),args.started)

if __name__=='__main__':raise SystemExit(main())
