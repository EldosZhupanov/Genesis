"""FP32 gate003: reviewed logger integration; immutable001 numerical worker.

Parent is stdlib-only and single-native-thread. No CUDA imports at module import.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
ENTRY_STARTED=time.monotonic()
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from tools import foundation_fp32_backward002 as prior
from tools import foundation_eventlog_repair_proposal as repair
base=prior.base
DESIGN=ROOT/'experiments/FOUNDATION-FP32-BACKWARD-003'
RESULT=ROOT/'results/foundation_fp32_backward_003'
PRIVATE_CACHE=base.DEPS/'triton_fp32_backward003_run001'


def settings():
    cfg=base.read(DESIGN/'CONFIG.json');old=base.read(ROOT/'experiments/FOUNDATION-FP32-BACKWARD-002/CONFIG.json')
    if cfg['experiment']!='FOUNDATION-FP32-BACKWARD-003':raise ValueError('Wrong experiment')
    if {k:v for k,v in cfg.items() if k!='experiment'}!={k:v for k,v in old.items() if k!='experiment'}:
        raise ValueError('Frozen numerical/resource contract changed')
    base.common.contract(cfg)
    return cfg


def bind():
    for module in (prior,base):
        module.DESIGN=DESIGN;module.RESULT=RESULT;module.PRIVATE_CACHE=PRIVATE_CACHE;module.settings=settings


def require_single_thread():
    # pthread_sigmask is per-thread. Native threads matter even if invisible to
    # threading.active_count(). Refuse before installing timers or creating child.
    tasks=sorted(p.name for p in Path('/proc/self/task').iterdir())
    if len(tasks)!=1:raise RuntimeError('SUPERVISOR_SINGLE_THREAD_REQUIRED: '+','.join(tasks))
    return tasks


class Supervisor(prior.Supervisor):
    def __init__(self,*args,campaign_started=None,**kwargs):
        require_single_thread()
        if campaign_started is not None:
            elapsed=time.monotonic()-campaign_started
            # Count pre-launch dependency/hash/Git checks; keep250ms for Python
            # startup outside this module. Never add this prefix to the budget.
            for name,default in [('budget',300),('work',280),('cleanup',288)]:
                kwargs[name]=kwargs.get(name,default)-elapsed-(.25 if name=='budget' else 0)
        super().__init__(*args,**kwargs)
        self.log('single_thread_verified',tasks=require_single_thread())

    def log(self,event,**data):
        try:return super().log(event,**data)
        except TimeoutError:raise
        except Exception as error:raise JournalFailure('Parent journal: '+str(error)) from error

    def execute(self,*args,**kwargs):
        require_single_thread()
        return super().execute(*args,**kwargs)


class JournalFailure(RuntimeError):pass


def snapshot(path,data):
    try:return prior.original.write(path,data)
    except TimeoutError:raise
    except Exception as error:raise JournalFailure('Snapshot '+str(path)+': '+str(error)) from error


class WitnessJournal:
    def __init__(self,output):self.output=Path(output);self.failure=None

    def failed(self,kind,error):
        if self.failure is not None:return
        self.failure=dict(status='HARNESS_LOGGING_FAIL',kind=kind,type=type(error).__name__,message=str(error),traceback=traceback.format_exc())
        try:
            with (self.output/'HARNESS_LOGGING_FAILURE.json').open('x') as f:
                json.dump(self.failure,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
        except BaseException as secondary:
            os.write(2,('HARNESS_LOGGING_FAIL '+repr(self.failure)+' secondary='+repr(secondary)+'\n').encode())

    def __call__(self,event_file,event_source,event_stage,/,**payload):
        try:
            if event_stage=='witness':
                witness=(self.output/payload['path']).resolve()
                witness.relative_to((self.output/'witnesses').resolve())
                if not witness.is_file() or base.sha(witness)!=payload['sha256']:
                    raise ValueError('Witness missing or SHA256 mismatch: '+payload['path'])
            if event_stage=='error' and ' in save\n' in payload.get('traceback',''):
                # The immutable worker catches torch.save errors itself. Preserve
                # its traceback and classify them separately from GPU numerics.
                self.failed('witness_save',RuntimeError(payload['type']+': '+payload['message']))
            return repair.append(event_file,event_source,event_stage,**payload)
        except TimeoutError:raise
        except Exception as error:
            self.failed('journal_or_witness',error)
            raise JournalFailure(str(error)) from error


def events_at(output):
    p=Path(output)/'events.jsonl'
    return [json.loads(s) for s in p.read_text().splitlines()] if p.exists() else []


def reconcile(worker,events,error,elapsed,cleanup_errors,telemetry):
    result=prior.reconcile(worker,events,error,elapsed,cleanup_errors,telemetry)
    complete=len([x for x in events if x['stage']=='gradient_pass'])==4
    final_memory=any(x['stage']=='allocator_bytes' and x.get('where')=='final_observation' for x in events)
    if result.get('MEMORY')=='PASS' and not (complete and final_memory):result['MEMORY']='PARTIAL'
    result['LOGGER_INTEGRATION']='HARNESS_LOGGING_FAIL' if error and error.get('type')=='JournalFailure' else result.get('LOGGER_INTEGRATION','NOT_TESTED')
    expected_exit=bool(error and error.get('type')=='RuntimeError' and error.get('message')=='worker exit 2' and result.get('first_error'))
    result['SUPERVISOR']='PASS' if (not error or expected_exit) and not cleanup_errors and elapsed<300 else ('FAIL' if cleanup_errors else 'PARTIAL')
    result['supervisor_scope']='Owned lifecycle/deadline; an explicitly recorded worker exit2 is a separate scientific/harness result'
    if result['LOGGER_INTEGRATION']=='HARNESS_LOGGING_FAIL':result['FP32_GATE']='NO-GO'
    if result.get('FP32_GATE')=='GO' and (result['LOGGER_INTEGRATION']!='PASS' or result['SUPERVISOR']!='PASS' or result['MEMORY']!='PASS'):
        result['FP32_GATE']='PARTIAL'
    return result


def worker(output,started):
    bind();journal=WitnessJournal(output);base.append=journal;prior.append=journal
    result_code=2;escaped=None
    try:result_code=prior.worker(output,started)
    except BaseException as error:
        escaped=dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc())
        if not isinstance(error,(TimeoutError,JournalFailure)) and ' in write\n' in escaped['traceback']:
            journal.failed('worker_summary_serialization',error)
    p=Path(output)/'WORKER_SUMMARY.json'
    inner=base.read(p) if p.exists() else base.initial_status()
    # Retain inner coarse classification before adding003 source-bound semantics.
    snapshot(Path(output)/'INNER_WORKER_SUMMARY.json',inner)
    status=dict(inner);events=events_at(output)
    witnesses=[x for x in events if x['stage']=='witness']
    status['LOGGER_INTEGRATION']='HARNESS_LOGGING_FAIL' if journal.failure else ('PASS' if witnesses else 'NOT_TESTED')
    if journal.failure:
        status['inherited_first_error']=status.get('first_error')
        status['first_error']=dict(phase='HARNESS_LOGGING',**journal.failure)
        status['FP32_GATE']='NO-GO';result_code=2
        if not any(x['stage']=='backward' for x in events):status['FP32_BACKWARD']='NOT_TESTED'
    elif escaped:
        status['first_error']=dict(phase='WORKER_RUNTIME',**escaped);status['FP32_GATE']='PARTIAL';result_code=2
    if not any(x['stage']=='backward' for x in events):status['GRADIENTS']='NOT_TESTED'
    if len([x for x in events if x['stage']=='gradient_pass'])!=4 and status['MEMORY']=='PASS':status['MEMORY']='PARTIAL'
    snapshot(p,status)
    return result_code


def run(output):
    require_single_thread();cfg=settings();dep=base.verify_wheels()
    if dep['installed_versions']!=cfg['expected_versions']:raise ValueError('Dependency version drift')
    base.cache_audit.verify_manifest(base.read(DESIGN/'PRESERVED_FILES.json')['sha256'])
    base.cache_audit.verify_manifest(base.read(ROOT/'experiments/FOUNDATION-KERNEL-MISSING-001/CACHE_REVIEW.json')['sha256'],base.cache_audit.OLD_CACHE)
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,timeout=3):raise RuntimeError('Clean frozen Git required')
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True,timeout=3).strip()
    review=base.read(DESIGN/'PRE_RUN_REVIEW.json')
    if review['status']!='PASS_PRE_RUN':raise RuntimeError('No exact source-bound approval')
    base.cache_audit.verify_manifest(review['source_sha256'])
    base.cache_audit.verify_manifest(base.read(DESIGN/'CACHE_SEED.json')['sha256'],PRIVATE_CACHE)
    if output.exists():raise FileExistsError('No overwrite/resume')
    with (RESULT/'CAMPAIGN_CLAIM.json').open('x') as f:
        json.dump(dict(pid=os.getpid(),output=str(output),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())),f);f.flush();os.fsync(f.fileno())
    s=Supervisor(output,campaign_started=ENTRY_STARTED);summary=None;events=[]
    env={**os.environ,**cfg['environment'],'TRITON_CACHE_DIR':str(PRIVATE_CACHE),'PYTHONDONTWRITEBYTECODE':'1','PYTHONUNBUFFERED':'1',
         'GENESIS_FP32_PARENT_PID':str(os.getpid()),'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
    try:
        snapshot(output/'metadata.json',dict(experiment=cfg['experiment'],git_commit=head,git_dirty=False,
            source_sha256=review['source_sha256'],config=cfg,command=sys.argv,started_monotonic=ENTRY_STARTED,supervisor_started_monotonic=s.started,
            execution=dict(command_line=sys.argv,seeds=[],fixture_mode='Frozen fixed tensors, no random new inputs',timeout_seconds=300,start_time_iso=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())),
            host=dict(os=list(os.uname()),cpu=next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'UNKNOWN'),ram_bytes=os.sysconf('SC_PHYS_PAGES')*os.sysconf('SC_PAGE_SIZE'),python=sys.version,native_parent_tasks=require_single_thread()),
            environment={k:env[k] for k in (*cfg['environment'],'TRITON_CACHE_DIR','OMP_NUM_THREADS','MKL_NUM_THREADS')}))
        s.execute([sys.executable,__file__,'worker','--output',str(output),'--started',str(ENTRY_STARTED)],'worker',env=env,worker=True)
    except BaseException as error:s.fail(error)
    finally:
        try:
            s.telemetry('uuid,name,driver_version,memory.total,memory.used,memory.free','device',timeout=cfg['external_query_timeout_s'])
            s.telemetry('temperature.gpu,clocks.sm,clocks.mem,power.draw','thermal',timeout=cfg['external_query_timeout_s'])
        except BaseException as error:s.fail(error)
        try:elapsed=s.finish(restore=False)
        except BaseException as error:s.fail(error);elapsed=time.monotonic()-s.started
        try:
            if (output/'WORKER_SUMMARY.json').exists():summary=base.read(output/'WORKER_SUMMARY.json')
            events=events_at(output)
        except BaseException as error:s.fail(error)
        summary=reconcile(summary,events,s.first_error,elapsed,s.cleanup_errors,s.telemetry_records)
        snapshot(output/'WATCHDOG.json',dict(first_error=s.first_error,cleanup_errors=s.cleanup_errors,elapsed_s=elapsed,owned_remaining=sorted(s.owned)))
        snapshot(output/'SUMMARY.json',summary);summary.update(parent_elapsed_s=time.monotonic()-s.started,campaign_elapsed_s=time.monotonic()-ENTRY_STARTED,end_time_iso=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));snapshot(output/'SUMMARY.json',summary)
    print(json.dumps(summary,indent=2),flush=True);s.restore()
    return 0 if summary['FP32_GATE']=='GO' else 2


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['seed','preflight','run','worker','cpu-mock-worker']);p.add_argument('--output',type=Path);p.add_argument('--started',type=float);args=p.parse_args()
    if args.mode=='seed':
        bind();print(json.dumps(base.seed_cache(),indent=2));return 0
    if args.mode=='preflight':
        bind();result,_=base.cpu_preflight();print(json.dumps(result,indent=2));return 0
    if args.output is None:p.error('--output required')
    if args.mode=='run':return run(args.output.resolve())
    if args.started is None:p.error('--started required')
    if args.mode=='cpu-mock-worker':
        from tools.foundation_fp32_mock003 import execute
        return execute(args.output.resolve(),args.started)
    return worker(args.output.resolve(),args.started)

if __name__=='__main__':raise SystemExit(main())
