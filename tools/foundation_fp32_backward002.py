"""CUDA-first FP32 gate002. Frozen001 numerical worker, isolated telemetry.

No Torch/FLA/Triton or CUDA API use at module import or in parent supervisor.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from tools import foundation_fp32_backward001 as base
from tools import foundation_kernel003_a002 as original
from tools.foundation_cuda_diagnostic import append,uuid_key
DESIGN=ROOT/'experiments/FOUNDATION-FP32-BACKWARD-002'
RESULT=ROOT/'results/foundation_fp32_backward_002'
PRIVATE_CACHE=base.DEPS/'triton_fp32_backward002_run001'
NATIVE=base.native_queries
SMI='/usr/lib/wsl/lib/nvidia-smi'


def settings():
    cfg=base.read(DESIGN/'CONFIG.json');old=base.read(ROOT/'experiments/FOUNDATION-FP32-BACKWARD-001/CONFIG.json')
    for k,v in old.items():
        if k!='experiment' and cfg[k]!=v:raise ValueError('Changed frozen FP32 setting: '+k)
    if cfg['experiment']!='FOUNDATION-FP32-BACKWARD-002':raise ValueError('Wrong experiment')
    base.common.contract(cfg)
    return cfg


def bind():
    """Runtime paths only; the old source/numerical body is never edited."""
    base.DESIGN=DESIGN;base.RESULT=RESULT;base.PRIVATE_CACHE=PRIVATE_CACHE;base.settings=settings


def validate_intake(record,cfg):
    if uuid_key(record['uuid'])!=uuid_key(cfg['expected_gpu_uuid']):raise RuntimeError('Unexpected CUDA GPU UUID')
    if record['capability']!=[8,9]:raise RuntimeError('Expected CUDA SM89')
    if '4050' not in record['name']:raise RuntimeError('Expected RTX4050')
    if record['torch_free_bytes']<cfg['min_cuda_free_bytes']:raise MemoryError('Torch CUDA free limit')
    if record['allocated']>cfg['max_additional_allocated_bytes']:raise MemoryError('CUDA intake allocated limit')
    for key in ('driver','runtime'):
        data=record['native'][key]
        if data.get('version_status')!=0 or data.get('memory_status')!=0 or data.get('version_api_integer',0)<=0:
            raise RuntimeError('Native CUDA API failure: '+key)
        if data['free_bytes']<cfg['min_cuda_free_bytes']:raise MemoryError('Native CUDA free limit: '+key)
        if data['total_bytes']!=record['torch_total_bytes']:raise RuntimeError('CUDA total disagreement')
    if record['native']['driver']['version_api_integer']<record['native']['runtime']['version_api_integer']:
        raise RuntimeError('Driver API older than runtime')


class Supervisor(base.Supervisor):
    """Only telemetry-local command failures are isolated, never global limits."""
    def __init__(self,*args,**kwargs):
        self.telemetry_active=False;self.telemetry_local_error=None;self.telemetry_records=[]
        super().__init__(*args,**kwargs)

    def fail(self,error):
        if self.telemetry_active and time.monotonic()<self.final_end:
            if self.telemetry_local_error is None:
                self.telemetry_local_error=dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc())
            return
        super().fail(error)

    def telemetry(self,fields,kind,timeout=3,**test_injections):
        """Post-worker only. CPU tests inject fork delays, never production run."""
        if self.owned:
            rec=dict(kind=kind,status='SKIPPED_UNSETTLED_OWNED_PROCESS');self.telemetry_records.append(rec);return rec
        if time.monotonic()+timeout+.1>=self.final_end:
            rec=dict(kind=kind,status='SKIPPED_NO_BUDGET');self.telemetry_records.append(rec);return rec
        old_counter=self.counter;old_cleanup=len(self.cleanup_errors)
        self.telemetry_active=True;self.telemetry_local_error=None;t=time.monotonic();result=None
        try:
            result=self.execute([SMI,'--query-gpu='+fields,'--format=csv,noheader,nounits'],
                                'telemetry_'+kind,timeout=timeout,final=True,**test_injections)
        except BaseException as error:
            self.fail(error)
        finally:
            self.telemetry_active=False
        if len(self.cleanup_errors)!=old_cleanup or self.owned:
            super().fail(RuntimeError('Telemetry owned-process cleanup failure'))
        stem=f'{old_counter+1:03d}_telemetry_{kind}'
        # Keep absolute final deadline armed during log reads and writes.
        with self.limit(self.final_end):
            data={k:(self.output/(stem+'.'+k)).read_text(errors='replace') if (self.output/(stem+'.'+k)).exists() else '' for k in ('stdout','stderr')}
            rec=dict(kind=kind,status='PASS' if result is not None and self.telemetry_local_error is None else 'ERROR',
                     seconds=time.monotonic()-t,error=self.telemetry_local_error,**data)
            self.telemetry_records.append(rec);self.log('telemetry_result',**rec)
        return rec


def derive_status(worker,events):
    result=dict(worker or base.initial_status())
    verified=any(x['stage']=='cuda_intake_verified' for x in events)
    intake_error=next((x for x in events if x['stage']=='error' and x.get('phase')=='CUDA_INTAKE'),None)
    result['CUDA_INTAKE']='PASS' if verified else ('FAIL' if intake_error and intake_error.get('type')!='TimeoutError' else 'NOT_TESTED')
    cache=[x for x in events if x['stage']=='compiler_return']
    result['CACHE_REUSE']='PASS' if any(x['cache_status']=='INHERITED_DISK_HIT' for x in cache) else 'NOT_TESTED'
    return result


def reconcile(worker,events,error,elapsed,cleanup_errors,telemetry):
    result=base.reconcile(derive_status(worker,events),error,elapsed,cleanup_errors)
    valid=[x for x in telemetry if x['status']=='PASS' and x.get('stdout','').strip()]
    result['TELEMETRY_COMPLETENESS']='PARTIAL' if valid else 'UNAVAILABLE'
    result['telemetry_scope']='Post-worker snapshots only; no thermal/clock measurement during timed operators'
    result['telemetry_results']=telemetry
    if result['CUDA_INTAKE']=='FAIL':result['FP32_GATE']='NO-GO'
    return result


def worker(output,started):
    bind();cfg=settings();calls=0
    def checked_native():
        nonlocal calls
        import torch
        native=NATIVE();props=torch.cuda.get_device_properties(0);free,total=torch.cuda.mem_get_info()
        record=dict(name=props.name,uuid=str(props.uuid),capability=[props.major,props.minor],
                    torch_free_bytes=free,torch_total_bytes=total,allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved(),native=native)
        append(output/'events.jsonl','worker','cuda_native_observation',call=calls,**record)
        validate_intake(record,cfg)
        if calls==0:append(output/'events.jsonl','worker','cuda_intake_verified',**record)
        calls+=1;return native
    base.native_queries=checked_native
    return base.worker(output,started)


def run(output):
    cfg=settings();dep=base.verify_wheels()
    if dep['installed_versions']!=cfg['expected_versions']:raise ValueError('Dependency version drift')
    base.cache_audit.verify_manifest(base.read(DESIGN/'PRESERVED_FILES.json')['sha256'])
    base.cache_audit.verify_manifest(base.read(ROOT/'experiments/FOUNDATION-KERNEL-MISSING-001/CACHE_REVIEW.json')['sha256'],base.cache_audit.OLD_CACHE)
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT):raise RuntimeError('Clean frozen Git required')
    review=base.read(DESIGN/'PRE_RUN_REVIEW.json')
    if review['status']!='PASS_PRE_RUN':raise RuntimeError('No source-bound approval')
    base.cache_audit.verify_manifest(review['source_sha256']);base.cache_audit.verify_manifest(base.read(DESIGN/'CACHE_SEED.json')['sha256'],PRIVATE_CACHE)
    if output.exists():raise FileExistsError('No overwrite/resume')
    with (RESULT/'CAMPAIGN_CLAIM.json').open('x') as f:
        json.dump(dict(pid=os.getpid(),output=str(output),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())),f);f.flush();os.fsync(f.fileno())
    s=Supervisor(output);summary=None;events=[]
    env={**os.environ,**cfg['environment'],'TRITON_CACHE_DIR':str(PRIVATE_CACHE),'PYTHONDONTWRITEBYTECODE':'1','PYTHONUNBUFFERED':'1',
         'GENESIS_FP32_PARENT_PID':str(os.getpid()),'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
    try:
        original.write(output/'metadata.json',dict(experiment=cfg['experiment'],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),git_dirty=False,
            source_sha256=review['source_sha256'],config=cfg,command=sys.argv,started_monotonic=s.started,
            environment={k:env[k] for k in (*cfg['environment'],'TRITON_CACHE_DIR','OMP_NUM_THREADS','MKL_NUM_THREADS')}))
        # No NVIDIA command before or during the owned CUDA worker.
        s.execute([sys.executable,__file__,'worker','--output',str(output),'--started',str(s.started)],'worker',env=env,worker=True)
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
            if (output/'events.jsonl').exists():events=[json.loads(x) for x in (output/'events.jsonl').read_text().splitlines()]
        except BaseException as error:s.fail(error)
        summary=reconcile(summary,events,s.first_error,elapsed,s.cleanup_errors,s.telemetry_records)
        original.write(output/'WATCHDOG.json',dict(first_error=s.first_error,cleanup_errors=s.cleanup_errors,elapsed_s=elapsed,owned_remaining=sorted(s.owned)))
        original.write(output/'SUMMARY.json',summary);summary['parent_elapsed_s']=time.monotonic()-s.started;original.write(output/'SUMMARY.json',summary)
    print(json.dumps(summary,indent=2),flush=True);s.restore()
    return 0 if summary['FP32_GATE']=='GO' else 2


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['seed','preflight','run','worker']);p.add_argument('--output',type=Path);p.add_argument('--started',type=float);args=p.parse_args()
    if args.mode=='seed':
        bind();print(json.dumps(base.seed_cache(),indent=2));return 0
    if args.mode=='preflight':
        bind();result,_=base.cpu_preflight();print(json.dumps(result,indent=2));return 0
    if args.output is None:p.error('--output required')
    if args.mode=='run':return run(args.output.resolve())
    if args.started is None:p.error('--started required')
    return worker(args.output.resolve(),args.started)

if __name__=='__main__':raise SystemExit(main())
