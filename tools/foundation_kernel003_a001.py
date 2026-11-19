"""Kernel003 amendment A001: one independently reviewed <=300s GPU campaign.

Historical protocol/tools/results are immutable. Only pure helpers/CPU fixtures
are reused. No imports of torch/FLA/Triton at module import time.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import threading
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from tools.foundation_kernel003 import DEPS,EXP,cases,error_metrics,memory_estimate,objective,sha,verify_wheels,write
from tools.foundation_cuda_diagnostic import append,kill_owned_group,native_queries

AMEND=EXP/'amendments/A001'
KEYS=('CUDA_EXECUTION','FLA_IMPORT','RECURRENT_KERNEL','CHUNK_KERNEL','GRADIENTS','BF16')


def settings():
    return json.loads((AMEND/'CONFIG.json').read_text())


def contract(cfg):
    if (cfg['max_additional_allocated_bytes']!=512*2**20 or
        cfg['min_cuda_free_bytes']!=1024*2**20 or cfg['budget_s']!=300):
        raise ValueError('A001 authorizes exactly512MiB/1024MiB/300s')
    if max(x['estimated_allocated_bound_bytes'] for x in cfg['memory_estimates'])>cfg['max_additional_allocated_bytes']:
        raise MemoryError('Static memory allowance exceeds approved cap')
    if not cfg['execution_authorized']:
        raise ValueError('No prospective execution authorization')


def dependencies():
    found=verify_wheels()
    if found['installed_versions']!=settings()['expected_versions']:
        raise RuntimeError('Installed dependency versions differ from reviewed configuration')
    return found


def sample_memory(cuda,emit,baseline,cfg,where):
    """Persist exact bytes first, even if a subsequent allocator read fails."""
    free,total=cuda.mem_get_info()
    emit('cuda_bytes',where=where,api='torch.cuda.mem_get_info',free_bytes=free,total_bytes=total)
    counters=dict(allocated=cuda.memory_allocated(),reserved=cuda.memory_reserved(),
                  peak_allocated=cuda.max_memory_allocated(),peak_reserved=cuda.max_memory_reserved())
    emit('allocator_bytes',where=where,baseline=baseline,**counters)
    if counters['peak_allocated']-baseline>cfg['max_additional_allocated_bytes']:
        raise MemoryError('Additional PyTorch allocated cap exceeded')
    if free<cfg['min_cuda_free_bytes']:
        raise MemoryError('Insufficient remaining CUDA free memory')
    return free,total,counters


def compare(actual,expected,tolerance,relative_limit=None):
    if tuple(actual.shape)!=tuple(expected.shape):
        raise AssertionError(f'Shape mismatch {tuple(actual.shape)} != {tuple(expected.shape)}')
    report=error_metrics(actual,expected,tolerance)
    if relative_limit is not None:
        report['pass_'] &= report['relative_l2']<=relative_limit
    return {k:(v if not isinstance(v,float) or math.isfinite(v) else None) for k,v in report.items()}


def classify(error):
    return 'PARTIAL' if isinstance(error,TimeoutError) else 'NO-GO'


def record_failure(status,phase,dtype,error,memory_violation=False):
    if phase in status and dtype!='bf16' and not isinstance(error,TimeoutError):status[phase]='FAIL'
    if dtype=='bf16' and phase in ('RECURRENT_KERNEL','CHUNK_KERNEL','GRADIENTS') and not isinstance(error,TimeoutError):
        status['BF16']='FAIL'
    if memory_violation:status['MEMORY_BUDGET']='FAIL'
    status['OVERALL_KERNEL_GATE']=classify(error)
    status['first_error']=dict(phase=phase,dtype=dtype,type=type(error).__name__,message=str(error))


def final_observation_failure(status,error):
    if isinstance(error,MemoryError):
        status['MEMORY_BUDGET']='FAIL';status['OVERALL_KERNEL_GATE']='NO-GO'
    else:
        if status['MEMORY_BUDGET']!='FAIL':status['MEMORY_BUDGET']='NOT_TESTED'
        if status['OVERALL_KERNEL_GATE']!='NO-GO':status['OVERALL_KERNEL_GATE']='PARTIAL'
    status['final_observation_error']=dict(type=type(error).__name__,message=str(error))


def final_status(worker,watch):
    result=dict(worker)
    uncertain=(watch.get('SIGTERM') or watch.get('SIGKILL') or watch.get('external_error') or
               watch.get('elapsed_s',301)>300 or watch.get('exit_code')!=0 or
               watch.get('cleanup_error') or watch.get('cleanup',{}).get('outcome')=='ERROR')
    if uncertain and result.get('OVERALL_KERNEL_GATE')!='NO-GO':
        result['OVERALL_KERNEL_GATE']='PARTIAL'
    result['parent_watch_verified']=not bool(uncertain)
    return result


def smi_query(fields,stage,remaining,log,run_command=subprocess.run):
    """Keep partial raw output even when a bounded external observation times out."""
    left=remaining()
    if left<=0:raise TimeoutError('Parent observation deadline')
    command=['nvidia-smi','--query-gpu='+fields,'--format=csv,noheader,nounits']
    t=time.monotonic()
    try:
        result=run_command(command,capture_output=True,text=True,timeout=min(1,left))
    except BaseException as error:
        def decode(value):return value.decode(errors='replace') if isinstance(value,bytes) else value
        log('external',at=stage,fields=fields,command=command,stdout=decode(getattr(error,'stdout',None)),
            stderr=decode(getattr(error,'stderr',None)),returncode=None,error=repr(error),
            call_start=t,call_end=time.monotonic())
        raise
    log('external',at=stage,fields=fields,command=command,stdout=result.stdout,stderr=result.stderr,
        returncode=result.returncode,call_start=t,call_end=time.monotonic())
    if result.returncode:raise RuntimeError('External nvidia-smi failed')


def arm_watchdog(pgid,started,emit,term_s=280,kill_s=288):
    """Absolute timers signal only our group, even if its leader has exited."""
    alarms=[]
    def send(sig,name):
        outcome='ABSENT'
        try:os.killpg(pgid,sig);outcome='SENT'
        except ProcessLookupError:pass
        emit(name,outcome=outcome,elapsed_s=time.monotonic()-started)
    for deadline,sig,name in ((term_s,signal.SIGTERM,'SIGTERM'),(kill_s,signal.SIGKILL,'SIGKILL')):
        timer=threading.Timer(max(0,started+deadline-time.monotonic()),send,args=(sig,name))
        timer.daemon=True;timer.start();alarms.append(timer)
    return alarms


def preflight():
    from tools.audit_foundation_kernel003 import audit
    cfg=settings();contract(cfg)
    dependency=dependencies()
    assert dependency['installed_versions']['torch']=='2.13.0'
    assert dependency['installed_versions']['triton']=='3.7.1'
    assert cfg['memory_estimates']==[memory_estimate(t,d) for t in cfg['T'] for d in (4,2)]
    protected=json.loads((AMEND/'PRESERVED_FILES.json').read_text())['sha256']
    for p,h in protected.items():
        if sha(ROOT/p)!=h:raise RuntimeError('Changed protected file '+p)
    return dict(dependencies=dependency,cpu_audit=audit(),protected_files=len(protected),
                memory_max_estimate=max(x['estimated_allocated_bound_bytes'] for x in cfg['memory_estimates']),
                proposed_cap=cfg['max_additional_allocated_bytes'],gpu_execution=False)


def worker(output,started):
    cfg=settings();contract(cfg)
    if str(os.getppid())!=os.environ.get('GENESIS_A001_PARENT_PID') or os.getpgrp()!=os.getpid():
        raise RuntimeError('GPU worker must be launched by the owned-session watchdog parent')
    status={k:'NOT_TESTED' for k in KEYS}
    status.update(MEMORY_BUDGET='NOT_TESTED',OVERALL_KERNEL_GATE='PARTIAL',completed_matrices=[])
    phase='CUDA_EXECUTION';dtype=None;failure=None;baseline=0
    def emit(stage,**values):
        append(output/'events.jsonl','worker',stage,**values)
    def remaining():
        if time.monotonic()-started>=cfg['cooperative_s']:
            raise TimeoutError('A001 cooperative cutoff; stop without retry')
    def memory(where):
        return sample_memory(torch.cuda,emit,baseline,cfg,where)
    def save(name,values):
        path=output/'witnesses'/name
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():raise FileExistsError(str(path))
        torch.save(values,path)
        emit('witness',witness_path=str(path.relative_to(output)),sha256=sha(path))
    def checked(label,actual,expected,tol,rel=None):
        report=compare(actual.detach().cpu(),expected,tol,rel)
        emit('comparison',label=label,**report)
        if not report['pass_']:raise AssertionError('Numerical mismatch: '+label)
    try:
        # This is the first torch import in the bounded GPU child.
        import torch
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        emit('torch_imported',version=torch.__version__,cuda_build=torch.version.cuda,python=sys.version)
        if str(torch.__version__)!=cfg['expected_runtime_torch']:
            raise RuntimeError('Unexpected Torch runtime before CUDA initialization')
        torch.cuda.init()
        baseline=torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        free,total,_=memory('intake')
        # Preserve headroom for the entire allowed tensor budget plus the declared
        # untracked-driver allowance. Sampling cannot prove continuous isolation.
        if free<cfg['min_cuda_free_bytes']+cfg['max_additional_allocated_bytes']+128*2**20:
            raise MemoryError('Intake lacks conservative allocation+driver headroom')
        props=torch.cuda.get_device_properties(0)
        emit('device',name=props.name,uuid=str(props.uuid),capability=[props.major,props.minor],
             physical_total_bytes=props.total_memory,native=native_queries())
        if (props.major,props.minor)!=(8,9):raise RuntimeError('Expected RTX4050 SM89')
        # PyTorch's fraction limits allocator-reserved memory, a conservative extra
        # guard. Allocated and reserved are separately measured, never conflated.
        fraction=(baseline+cfg['max_additional_allocated_bytes'])/props.total_memory
        torch.cuda.set_per_process_memory_fraction(fraction)
        emit('allocator_reserved_limit',fraction=fraction,bytes=baseline+cfg['max_additional_allocated_bytes'])
        remaining()
        before=time.monotonic();x=torch.ones((1,2,16,32),device='cuda');torch.cuda.synchronize()
        emit('allocation_pass',seconds=time.monotonic()-before,shape=list(x.shape))
        memory('allocation')
        before=time.monotonic();out=torch.nn.functional.scaled_dot_product_attention(x,x,x,is_causal=True)
        torch.cuda.synchronize();sdpa_s=time.monotonic()-before
        save('SDPA.pt',dict(output=out.cpu()))
        if not torch.equal(out,torch.ones_like(out)):raise AssertionError('SDPA ones smoke failed')
        emit('SDPA_pass',seconds=sdpa_s);memory('SDPA');del x,out
        status['CUDA_EXECUTION']='PASS';status['MEMORY_BUDGET']='PASS'
        phase='FLA_IMPORT';remaining()
        emit('dependencies_verified',**dependencies())
        sys.path[:0]=[str(DEPS/'fla-core'),str(DEPS/'einops')]
        before=time.monotonic()
        import triton
        import triton.compiler as compiler
        original_compile=compiler.compile
        def observed_compile(*args,**kwargs):
            t=time.monotonic();emit('compiler_begin')
            try:return original_compile(*args,**kwargs)
            finally:emit('compiler_end',seconds=time.monotonic()-t)
        compiler.compile=observed_compile # before FLA import or first JIT binder
        import fla
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule,fused_recurrent_gated_delta_rule
        operators={'recurrent':fused_recurrent_gated_delta_rule,'chunk':chunk_gated_delta_rule}
        emit('FLA_imported',seconds=time.monotonic()-before,triton=triton.__version__,fla_file=fla.__file__,
             source_paths={k:sys.modules[v.__module__].__file__ for k,v in operators.items()})
        status['FLA_IMPORT']='PASS';memory('FLA_import')

        def call(kind,xs,tag,final=True,record=True):
            remaining()
            emit('operator_begin',kind=kind,tag=tag,shapes=[list(x.shape) for x in xs],
                 dtypes=[str(x.dtype) for x in xs]) if record else None
            torch.cuda.synchronize();t=time.monotonic()
            o,s=operators[kind](q=xs[0].contiguous(),k=xs[1].contiguous(),v=xs[2].contiguous(),
                g=xs[3].contiguous(),beta=xs[4].contiguous(),initial_state=xs[5].contiguous(),
                scale=1.,output_final_state=final,state_v_first=False,use_qk_l2norm_in_kernel=False,
                use_beta_sigmoid_in_kernel=False,allow_neg_eigval=False,
                **({'chunk_size':64} if kind=='chunk' else {}))
            torch.cuda.synchronize();seconds=time.monotonic()-t
            if record:
                save(tag+'.pt',dict(output=o.detach().cpu(),state=None if s is None else s.detach().cpu()))
                emit('operator_end',kind=kind,tag=tag,seconds=seconds)
                memory(tag)
            if o.shape!=xs[2].shape or o.dtype!=xs[0].dtype:raise AssertionError('Output shape/dtype mismatch')
            if final and (s.shape!=xs[5].shape or s.dtype!=torch.float32):raise AssertionError('State axes/dtype mismatch')
            if not final and s is not None:raise AssertionError('final_state=False returned state')
            return o,s,seconds

        for dtype in ('fp32','bf16'):
            for kind in ('recurrent','chunk'):
                phase='RECURRENT_KERNEL' if kind=='recurrent' else 'CHUNK_KERNEL'
                for case in [c for c in cases() if c['dtype']==dtype]:
                    data=torch.load(EXP/'preflight'/(case['id']+'.pt'),weights_only=True)
                    xs=[x.cuda() for x in data['inputs']];memory(case['id']+'/inputs')
                    tol=cfg['tolerances'][dtype][kind];tag=case['id']+'/'+kind
                    with torch.no_grad():
                        o,s,_=call(kind,xs,tag+'/full')
                        checked(tag+'/output',o,data['output'],tol);checked(tag+'/state',s,data['state'],tol)
                        if kind=='chunk':
                            rec=torch.load(output/'witnesses'/case['id']/'recurrent/full.pt',weights_only=True)
                            checked(tag+'/cross_output',o,rec['output'],tol)
                            checked(tag+'/cross_state',s,rec['state'],tol);del rec
                        cut=case['T']//2
                        a,h,_=call(kind,[x[:,:cut] for x in xs[:5]]+[xs[5]],tag+'/left')
                        b,h,_=call(kind,[x[:,cut:] for x in xs[:5]]+[h],tag+'/right')
                        checked(tag+'/split_output',torch.cat((a,b),1),data['output'],tol)
                        checked(tag+'/split_state',h,data['state'],tol)
                        if case['T']==16:
                            h=xs[5];tokens=[]
                            for t in range(16):
                                ot,h,_=call('recurrent',[x[:,t:t+1] for x in xs[:5]]+[h],tag+f'/token{t:02d}')
                                tokens.append(ot)
                            checked(tag+'/token_output',torch.cat(tokens,1),data['output'],tol)
                            checked(tag+'/token_state',h,data['state'],tol)
                            changed=[x.clone() for x in xs];changed[2][:,cut:]*=-3
                            alt,_,_=call(kind,changed,tag+'/altered')
                            repeat,_,_=call(kind,xs,tag+'/repeat')
                            _,_,_=call(kind,xs,tag+'/no_final',final=False)
                            checked(tag+'/causal',alt[:,:cut],o[:,:cut].cpu(),tol)
                            checked(tag+'/repeat',repeat,o.cpu(),dict(atol=0.,rtol=0.))
                            del changed,alt,repeat,tokens,ot
                    emit('case_pass',case=case,kind=kind)
                    del data,xs,o,s,a,b,h
                status['completed_matrices'].append(dtype+'/'+kind)
                status[phase]='PASS';emit('matrix_pass',dtype=dtype,kind=kind)
            phase='GRADIENTS'
            for case in [c for c in cases() if c['dtype']==dtype and c['gradient']]:
                data=torch.load(EXP/'preflight'/(case['id']+'.pt'),weights_only=True)
                with torch.enable_grad():
                    xs=[x.cuda().requires_grad_(True) for x in data['inputs']]
                    o,s,_=call('chunk',xs,case['id']+'/gradient_forward')
                    remaining();torch.cuda.synchronize();before=time.monotonic()
                    gradients=torch.autograd.grad(objective(o.float(),s),xs)
                    torch.cuda.synchronize();seconds=time.monotonic()-before
                    save(case['id']+'/gradients.pt',dict(gradients=[x.cpu() for x in gradients]))
                    emit('backward_completed',case=case,seconds=seconds);memory(case['id']+'/backward')
                    for name,g,e in zip(('q','k','v','g','beta','h0'),gradients,data['gradients']):
                        checked(case['id']+'/gradient/'+name,g,e,cfg['tolerances'][dtype]['gradient'],
                                cfg['gradient_relative_l2_limit'][dtype])
                emit('gradient_case_pass',case=case)
                del xs,o,s,gradients,data
            status['GRADIENTS']='PASS'
            if dtype=='bf16':status['BF16']='PASS'
        phase='TIMING'
        for dtype in ('fp32','bf16'):
            for T in cfg['T']:
                case=next(c for c in cases() if c['dtype']==dtype and c['T']==T and c['state']=='nonzero' and c['regime']=='negative')
                data=torch.load(EXP/'preflight'/(case['id']+'.pt'),weights_only=True)
                xs=[x.cuda() for x in data['inputs']]
                with torch.no_grad():
                    for kind in ('recurrent','chunk'):
                        for _ in range(2):call(kind,xs,'warmup',record=False)
                        samples=[call(kind,xs,'timing',record=False)[2] for _ in range(5)]
                        emit('timing',case=case,operation=kind+'_forward',samples_s=samples)
                        memory('timing/'+case['id']+'/'+kind)
                    one=[x[:,:1] for x in xs[:5]]+[xs[5]]
                    for _ in range(2):call('recurrent',one,'warmup',record=False)
                    emit('timing',case=case,operation='recurrent_step',samples_s=[call('recurrent',one,'timing',record=False)[2] for _ in range(5)])
                    _,state,_=call('recurrent',xs,'transfer_warmup',record=False)
                    for _ in range(2):state.cpu();torch.cuda.synchronize()
                    samples=[]
                    for _ in range(5):
                        remaining();torch.cuda.synchronize();t=time.monotonic();state.cpu();torch.cuda.synchronize();samples.append(time.monotonic()-t)
                    emit('timing',case=case,operation='state_device_to_host',samples_s=samples)
                def backward():
                    with torch.enable_grad():
                        z=[x.detach().requires_grad_(True) for x in xs]
                        o,s,_=call('chunk',z,'backward_timing',record=False)
                        loss=objective(o.float(),s)
                        remaining();torch.cuda.synchronize();t=time.monotonic()
                        torch.autograd.grad(loss,z);torch.cuda.synchronize()
                        return time.monotonic()-t
                for _ in range(2):backward()
                emit('timing',case=case,operation='chunk_backward',samples_s=[backward() for _ in range(5)])
                memory('timing/'+case['id'])
                del xs,one,state,data
        remaining();memory('completed');emit('native_final',queries=native_queries())
        status['OVERALL_KERNEL_GATE']='GO'
    except BaseException as error:
        failure=error
        violation=isinstance(error,MemoryError) or ('torch' in locals() and isinstance(error,torch.OutOfMemoryError))
        record_failure(status,phase,dtype,error,violation)
        emit('error',phase=phase,dtype=dtype,type=type(error).__name__,message=str(error),traceback=traceback.format_exc())
    finally:
        if 'torch' in locals() and torch.cuda.is_initialized():
            try:memory('final_observation')
            except BaseException as error:
                emit('final_observation_error',type=type(error).__name__,message=str(error))
                final_observation_failure(status,error)
        status['elapsed_s']=time.monotonic()-started
        write(output/'WORKER_SUMMARY.json',status)
    return 0 if status['OVERALL_KERNEL_GATE']=='GO' else 2


def run(output):
    cfg=settings();contract(cfg)
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT):
        raise RuntimeError('Freeze source, amendment, CPU preflight and independent review before GPU')
    review=json.loads((AMEND/'PRE_RUN_REVIEW.json').read_text())
    if review['status']!='PASS_PRE_RUN':raise RuntimeError('Independent pre-run review missing')
    for p,h in review['source_sha256'].items():
        if sha(ROOT/p)!=h:raise RuntimeError('Reviewed source changed: '+p)
    dependency=dependencies()
    if output.exists():raise FileExistsError('Never overwrite or resume a campaign')
    # Prevent retries into a different directory under this amendment, too.
    root=ROOT/'results/foundation_kernel_003/A001'
    if (root/'CAMPAIGN_CLAIM.json').exists():raise RuntimeError('A001 single campaign already claimed')
    root.mkdir(parents=True,exist_ok=True)
    with (root/'CAMPAIGN_CLAIM.json').open('x') as f:
        json.dump(dict(output=str(output),pid=os.getpid(),UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())),f);f.flush();os.fsync(f.fileno())
    output.mkdir(parents=True,exist_ok=False)
    cache=DEPS/'triton_kernel003_a001_run001'
    if cache.exists():raise FileExistsError('Fresh Triton cache required; no automatic deletion')
    env={**os.environ,**cfg['environment'],'TRITON_CACHE_DIR':str(cache),'PYTHONUNBUFFERED':'1',
         'GENESIS_A001_PARENT_PID':str(os.getpid()),
         'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
    started=time.monotonic();watch=dict(SIGTERM=False,SIGKILL=False,budget_s=300)
    child=None;alarms=[]
    def log(stage,**values):append(output/'parent.jsonl','parent',stage,**values)
    def timer(stage,**values):
        watch[stage]=True;log(stage,**values)
    def external(stage):
        for name,fields in (('device','uuid,name,driver_version,memory.total,memory.used,memory.free'),
                            ('thermal','temperature.gpu,clocks.sm,clocks.mem,power.draw')):
            smi_query(fields,stage+'/'+name,lambda:299-(time.monotonic()-started),log)
    paths=subprocess.check_output(['git','ls-files'],cwd=ROOT).decode().splitlines()
    write(output/'metadata.json',dict(experiment='FOUNDATION-KERNEL-003-A001',git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip(),
        git_dirty=False,command=sys.argv,python=sys.version,OS=platform.platform(),proc_version=Path('/proc/version').read_text(),
        dependencies=dependency,budget_s=300,started_UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        environment={k:env[k] for k in cfg['environment']}|{'TRITON_CACHE_DIR':str(cache)},
        source_sha256={p:sha(ROOT/p) for p in paths if p.startswith(('tools/foundation_kernel003','tools/audit_foundation_kernel003','src/genesis/foundation_gdn','experiments/FOUNDATION-KERNEL-003'))}))
    try:
        external('before_worker')
        with (output/'stdout.log').open('w') as stdout,(output/'stderr.log').open('w') as stderr:
            child=subprocess.Popen([sys.executable,__file__,'worker','--output',str(output),'--started',str(started)],cwd=ROOT,env=env,stdout=stdout,stderr=stderr,start_new_session=True)
            alarms=arm_watchdog(child.pid,started,timer,cfg['sigterm_s'],cfg['sigkill_s'])
            sampled=time.monotonic()
            while child.poll() is None:
                try:child.wait(timeout=.2)
                except subprocess.TimeoutExpired:pass
                if time.monotonic()-sampled>=5 and child.poll() is None:
                    external('during_worker');sampled=time.monotonic()
            watch['exit_code']=child.returncode
    except BaseException as error:
        watch['external_error']=repr(error);log('parent_error',message=repr(error),traceback=traceback.format_exc())
    finally:
        if child is not None:
            watch['cleanup']=kill_owned_group(child)
            if watch['cleanup'].get('outcome')=='ERROR':watch['cleanup_error']=watch['cleanup']
            try:child.wait(timeout=1);watch['exit_code']=child.returncode
            except subprocess.TimeoutExpired:watch['cleanup_error']='Worker did not reap after groupKILL'
        for alarm in alarms:alarm.cancel()
        try:external('after_worker')
        except BaseException as error:watch['external_error']=repr(error);log('final_external_error',message=repr(error))
        watch['elapsed_s']=time.monotonic()-started
        write(output/'WATCHDOG.json',watch)
        path=output/'WORKER_SUMMARY.json'
        summary=json.loads(path.read_text()) if path.exists() else dict(
            **{k:'NOT_TESTED' for k in KEYS},MEMORY_BUDGET='NOT_TESTED',OVERALL_KERNEL_GATE='PARTIAL',error='Missing worker summary; inspect durable journal')
        summary=final_status(summary,watch);write(output/'SUMMARY.json',summary)
    print(json.dumps(dict(watchdog=watch,summary=summary)),flush=True)
    return 0 if summary['OVERALL_KERNEL_GATE']=='GO' else 2


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['preflight','run','worker'])
    p.add_argument('--output',type=Path);p.add_argument('--started',type=float);args=p.parse_args()
    if args.mode=='preflight':print(json.dumps(preflight(),indent=2));return 0
    if args.output is None:p.error('--output required')
    if args.mode=='run':return run(args.output.resolve())
    if args.started is None:p.error('--started required for worker')
    return worker(args.output.resolve(),args.started)


if __name__=='__main__':raise SystemExit(main())
