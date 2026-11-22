"""One reviewed FP32-only FLA backward campaign, immutable A002 evidence/cache.

No Torch/FLA/Triton imports except explicit CPU preflight/audit or owned worker.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from tools import foundation_kernel003_a002 as prior
from tools import foundation_kernel003_a001 as common
from tools import foundation_kernel_missing001 as cache_audit
from tools.foundation_kernel003 import DEPS,EXP,sha,verify_wheels,objective
from tools.foundation_cuda_diagnostic import append,native_queries
DESIGN=ROOT/'experiments/FOUNDATION-FP32-BACKWARD-001'
RESULT=ROOT/'results/foundation_fp32_backward_001'
PRIVATE_CACHE=DEPS/'triton_fp32_backward001_run001'
NAMES=('q','k','v','log_alpha','beta','initial_state')


def read(path):return json.loads(Path(path).read_text())


def settings():
    cfg=read(DESIGN/'CONFIG.json');old=prior.settings()
    for k in ('environment','tolerances','gradient_relative_l2_limit','expected_versions','expected_runtime_torch',
              'max_additional_allocated_bytes','min_cuda_free_bytes','budget_s','cooperative_s','external_query_timeout_s'):
        if cfg[k]!=old[k]:raise ValueError('Changed original contract: '+k)
    common.contract(cfg)
    if cfg['cases']!=['fp32_T64_unit_nonzero','fp32_T64_negative_nonzero']:raise ValueError('Unexpected matrix')
    if cfg['warmup']!=2 or cfg['repeats']!=5 or cfg['backward_repeats']!=2:raise ValueError('Unexpected repetitions')
    return cfg


def group_members(pgid):
    """Observe only; never signal an arbitrary PID found in /proc."""
    result=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:fields=(p/'stat').read_text().rsplit(')',1)[1].split()
        except (FileNotFoundError,ProcessLookupError):continue
        if int(fields[2])==pgid:
            result.append(dict(pid=int(p.name),state=fields[0],starttime=fields[19]))
    return result


class Supervisor(prior.Supervisor):
    """Keep owned leader pinned until group descendants settle after SIGKILL."""
    def cleanup_pid(self,pid,deadline=None):
        deadline=self.cleanup_end if deadline is None else deadline
        if pid not in self.owned:raise RuntimeError('Unowned PID')
        began=time.monotonic()
        for sig in (signal.SIGTERM,signal.SIGKILL):
            for send in (os.killpg,os.kill):
                try:send(pid,sig)
                except ProcessLookupError:pass
        while True:
            # No waitpid/reap before this bounded group observation: the owned
            # zombie leader prevents PID/PGID reuse while signals remain eligible.
            leader=os.waitid(os.P_PID,pid,os.WEXITED|os.WNOHANG|os.WNOWAIT)
            members=group_members(pid)
            live=[x for x in members if x['state'] not in ('Z','X')]
            if leader is not None and not live:break
            if time.monotonic()>=deadline:
                self.log('cleanup_unsettled',pid=pid,members=members,seconds=time.monotonic()-began)
                raise TimeoutError('Owned process-group settlement deadline')
            time.sleep(.001)
        mask=signal.pthread_sigmask(signal.SIG_BLOCK,{signal.SIGALRM})
        try:
            got,status=os.waitpid(pid,os.WNOHANG)
            if got!=pid:raise RuntimeError('Pinned leader not reapable')
            self.owned.remove(pid)
        finally:signal.pthread_sigmask(signal.SIG_SETMASK,mask)
        self.log('cleanup_settled',pid=pid,seconds=time.monotonic()-began,zombie_members=[x for x in members if x['pid']!=pid])
        return status


def seed_cache():
    manifest=read(ROOT/'experiments/FOUNDATION-KERNEL-MISSING-001/CACHE_REVIEW.json')
    cache_audit.verify_manifest(manifest['sha256'],cache_audit.OLD_CACHE)
    # Recheck reviewed group structure, target, version and bytes before copy.
    if cache_audit.inspect_cache()!=manifest:raise ValueError('Old cache inventory changed')
    PRIVATE_CACHE.mkdir(exist_ok=False)
    for rel in manifest['reusable_files']:
        src=cache_audit.OLD_CACHE/rel;dst=PRIVATE_CACHE/rel;dst.parent.mkdir(parents=True,exist_ok=True)
        if src.name.startswith('__grp__'):
            data=read(src);data['child_paths']={n:str(dst.parent/n) for n in data['child_paths']}
            dst.write_text(json.dumps(data))
        else:shutil.copyfile(src,dst)
    cache_audit.verify_manifest(manifest['sha256'],cache_audit.OLD_CACHE)
    return dict(source_cache=str(cache_audit.OLD_CACHE),private_cache=str(PRIVATE_CACHE),
                sha256={str(p.relative_to(PRIVATE_CACHE)):sha(p) for p in sorted(PRIVATE_CACHE.rglob('*')) if p.is_file()},
                groups=manifest['complete_groups'],source_cache_unchanged=True)


def cpu_preflight():
    cfg=settings();deps=verify_wheels()
    if deps['installed_versions']!=cfg['expected_versions']:raise ValueError('Dependency versions changed')
    cache_audit.verify_manifest(read(DESIGN/'PRESERVED_FILES.json')['sha256'])
    cache_audit.verify_manifest(read(ROOT/'experiments/FOUNDATION-KERNEL-MISSING-001/CACHE_REVIEW.json')['sha256'],cache_audit.OLD_CACHE)
    import torch
    from genesis.foundation_gdn import scan,triangular_chunk
    torch.set_num_threads(2)
    if str(torch.__version__)!=cfg['expected_runtime_torch']:raise ValueError('Torch build mismatch')
    result={}
    for case in cfg['cases']:
        data=torch.load(EXP/'preflight'/(case+'.pt'),map_location='cpu',weights_only=True)
        inputs=[x.double().requires_grad_(True) for x in data['inputs']]
        o,s=scan(*inputs);a,b=triangular_chunk(*inputs,chunk_size=16)
        ga=torch.autograd.grad(objective(o,s),inputs);gb=torch.autograd.grad(objective(a,b),inputs)
        assert torch.allclose(o,a,atol=1e-10,rtol=1e-9) and torch.allclose(s,b,atol=1e-10,rtol=1e-9)
        for x,y,z in zip(ga,gb,data['gradients']):
            assert torch.allclose(x,y,atol=1e-10,rtol=1e-8) and torch.equal(x,z)
            assert torch.isfinite(x).all() and x.norm()>0
        result[case]=dict(gradients_scan=[x.detach() for x in ga],gradients_triangular=[x.detach() for x in gb],
                          output_scan=o.detach(),state_scan=s.detach(),output_triangular=a.detach(),state_triangular=b.detach())
    if torch.cuda.is_initialized():raise RuntimeError('CPU preflight initialized CUDA')
    return dict(status='CPU_PREFLIGHT_PASS',dependencies=deps,cuda_initialized=False),result


def initial_status():
    return dict(FP32_FORWARD='INHERITED_VALIDATED_A002',FP32_BACKWARD='NOT_TESTED',GRADIENTS='NOT_TESTED',
                MEMORY='PARTIAL',STEADY_TIMING='NOT_TESTED',BF16='NOT_TESTED',OVERALL_PRIMITIVE_GATE='PARTIAL',FP32_GATE='PARTIAL')


def reconcile(worker,error,elapsed,cleanup_errors=()):
    result=dict(worker or initial_status())
    if result.get('FP32_GATE')=='NO-GO' or any(result.get(k)=='FAIL' for k in ('FP32_BACKWARD','GRADIENTS','MEMORY')):result['FP32_GATE']='NO-GO'
    elif error or cleanup_errors or elapsed>=300:result['FP32_GATE']='PARTIAL'
    elif all(result.get(k)=='PASS' for k in ('FP32_BACKWARD','GRADIENTS','MEMORY','STEADY_TIMING')):result['FP32_GATE']='GO'
    else:result['FP32_GATE']='PARTIAL'
    result.update(OVERALL_PRIMITIVE_GATE='PARTIAL',BF16='NOT_TESTED',parent_first_error=error,parent_elapsed_s=elapsed,cleanup_errors=list(cleanup_errors))
    return result


def worker(output,started):
    cfg=settings()
    if str(os.getppid())!=os.environ.get('GENESIS_FP32_PARENT_PID') or os.getpgrp()!=os.getpid():raise RuntimeError('Owned supervisor required')
    status=initial_status();phase='CUDA_INTAKE';baseline=0
    def emit(stage,**kw):append(output/'events.jsonl','worker',stage,**kw)
    def remaining():
        if time.monotonic()-started>=cfg['cooperative_s']:raise TimeoutError('Cooperative deadline')
    def memory(where):return common.sample_memory(torch.cuda,emit,baseline,cfg,where)
    def save(name,data):
        p=output/'witnesses'/name;p.parent.mkdir(parents=True,exist_ok=True)
        if p.exists():raise FileExistsError(str(p))
        torch.save(data,p);emit('witness',path=str(p.relative_to(output)),sha256=sha(p))
    def checked(label,actual,expected,tol,rel=None):
        report=common.compare(actual,expected,tol,rel);emit('comparison',label=label,**report)
        if not report['pass_']:raise AssertionError('Numerical mismatch: '+label)
    try:
        import torch
        torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        emit('torch',version=torch.__version__,cuda_build=torch.version.cuda,python=sys.version)
        if str(torch.__version__)!=cfg['expected_runtime_torch']:raise RuntimeError('Torch runtime mismatch')
        torch.cuda.init();baseline=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
        free,total,_=memory('intake');props=torch.cuda.get_device_properties(0)
        emit('device',name=props.name,uuid=str(props.uuid),capability=[props.major,props.minor],native=native_queries())
        if (props.major,props.minor)!=(8,9):raise RuntimeError('Not SM89')
        if free<cfg['min_cuda_free_bytes']+cfg['max_additional_allocated_bytes']+128*2**20:raise MemoryError('Intake headroom insufficient')
        torch.cuda.set_per_process_memory_fraction((baseline+cfg['max_additional_allocated_bytes'])/props.total_memory)
        emit('allocator_limit',bytes=baseline+cfg['max_additional_allocated_bytes'])
        phase='FLA_IMPORT';remaining();deps=verify_wheels();emit('dependencies',**deps)
        sys.path[:0]=[str(DEPS/'fla-core'),str(DEPS/'einops')]
        import triton
        import triton.compiler as compiler
        original_compile=compiler.compile
        seed=read(DESIGN/'CACHE_SEED.json');eligible={g['hash']:g for g in seed['groups']};seen=set()
        def observed_compile(*args,**kwargs):
            t=time.monotonic();emit('compiler_begin')
            try:
                compiled=original_compile(*args,**kwargs);h=compiled.hash
                expected=eligible.get(h)
                if expected:
                    rel=expected['directory']+'/'+expected['name']+'.cubin'
                    if hashlib.sha256(compiled.asm['cubin']).hexdigest()!=seed['sha256'][rel]:raise ValueError('Cache binary hash mismatch')
                emit('compiler_return',kernel=compiled.name,hash=h,seconds=time.monotonic()-t,
                     cache_status='INHERITED_DISK_HIT' if expected else ('NEW_THIS_CAMPAIGN_REUSE' if h in seen else 'COLD_MISS'),
                     cubin_sha256=hashlib.sha256(compiled.asm['cubin']).hexdigest())
                seen.add(h);return compiled
            except BaseException as error:emit('compiler_error',type=type(error).__name__,message=str(error));raise
        compiler.compile=observed_compile
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        emit('FLA_import',triton=triton.__version__,source_path=sys.modules[chunk_gated_delta_rule.__module__].__file__)
        memory('FLA_import');oracles=torch.load(DESIGN/'CPU_ORACLES.pt',map_location='cpu',weights_only=True)
        def call(xs,tag,record=True):
            remaining();torch.cuda.synchronize();t=time.monotonic()
            o,s=chunk_gated_delta_rule(q=xs[0].contiguous(),k=xs[1].contiguous(),v=xs[2].contiguous(),g=xs[3].contiguous(),
                beta=xs[4].contiguous(),initial_state=xs[5].contiguous(),scale=1.,output_final_state=True,state_v_first=False,
                use_qk_l2norm_in_kernel=False,use_beta_sigmoid_in_kernel=False,allow_neg_eigval=False,chunk_size=64)
            torch.cuda.synchronize();wall=time.monotonic()-t
            if record:
                save(tag+'/forward.pt',dict(output=o.detach().cpu(),state=s.detach().cpu()))
                memory(tag+'/forward');emit('forward',tag=tag,wall_s=wall)
            if o.shape!=xs[2].shape or s.shape!=xs[5].shape or o.dtype!=torch.float32 or s.dtype!=torch.float32:raise AssertionError('Axes/dtype')
            return o,s,wall
        phase='FP32_BACKWARD'
        for case in cfg['cases']:
            data=torch.load(EXP/'preflight'/(case+'.pt'),map_location='cpu',weights_only=True);previous=None
            for repeat in range(cfg['backward_repeats']):
                phase='FP32_BACKWARD'
                tag=case+'/repeat'+str(repeat)
                xs=[x.cuda().requires_grad_(True) for x in data['inputs']];memory(tag+'/inputs')
                o,s,_=call(xs,tag)
                remaining();torch.cuda.synchronize();t=time.monotonic();emit('backward_begin',tag=tag)
                grads=torch.autograd.grad(objective(o.float(),s),xs);torch.cuda.synchronize();wall=time.monotonic()-t
                host=[x.detach().cpu() for x in grads]
                save(tag+'/gradients.pt',dict(gradients=host));memory(tag+'/backward');emit('backward',tag=tag,wall_s=wall)
                phase='GRADIENTS'
                for oracle_name in ('scan','triangular'):
                    oracle=oracles[case]
                    checked(tag+'/'+oracle_name+'/output',o.detach().cpu(),oracle['output_'+oracle_name],cfg['tolerances']['fp32']['chunk'])
                    checked(tag+'/'+oracle_name+'/state',s.detach().cpu(),oracle['state_'+oracle_name],cfg['tolerances']['fp32']['chunk'])
                    for name,g,e in zip(NAMES,host,oracle['gradients_'+oracle_name]):
                        checked(tag+'/'+oracle_name+'/'+name,g,e,cfg['tolerances']['fp32']['gradient'],cfg['gradient_relative_l2_limit']['fp32'])
                        norm=torch.linalg.vector_norm(g.double()).item();emit('gradient_norm',tag=tag,name=name,norm=norm)
                        if not torch.isfinite(g).all() or norm<=0:raise AssertionError('Nonfinite/zero gradient: '+name)
                if previous is not None:
                    for name,g,p in zip(NAMES,host,previous):
                        checked(case+'/repeat/'+name,g,p,cfg['tolerances']['fp32']['gradient'],cfg['gradient_relative_l2_limit']['fp32'])
                    emit('repeatability',case=case,bitwise_equal=all(torch.equal(g,p) for g,p in zip(host,previous)))
                previous=host;emit('gradient_pass',case=case,repeat=repeat)
                del xs,o,s,grads
            del data,previous,host
        status['FP32_BACKWARD']='PASS';status['GRADIENTS']='PASS'
        phase='MEMORY';memory('correctness_completed')
        phase='STEADY_TIMING';timings=[]
        for case in cfg['cases']:
            data=torch.load(EXP/'preflight'/(case+'.pt'),map_location='cpu',weights_only=True);xs=[x.cuda() for x in data['inputs']]
            for operation in ('chunk_forward','chunk_backward'):
                def measure():
                    remaining()
                    if operation=='chunk_backward':
                        z=[x.detach().requires_grad_(True) for x in xs];a,b,_=call(z,'timing',record=False);loss=objective(a.float(),b)
                    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize();t=time.monotonic();start.record()
                    if operation=='chunk_forward':
                        with torch.no_grad():a,b,_=call(xs,'timing',record=False)
                    else:torch.autograd.grad(loss,z)
                    end.record();torch.cuda.synchronize()
                    return dict(wall_s=time.monotonic()-t,gpu_ms=start.elapsed_time(end))
                for _ in range(cfg['warmup']):measure()
                compiler_before=len(seen)
                samples=[measure() for _ in range(cfg['repeats'])]
                if len(seen)!=compiler_before:raise RuntimeError('New compilation during steady timing')
                entry=dict(case=case,operation=operation,samples=samples);timings.append(entry);emit('timing',**entry);memory('timing/'+case+'/'+operation)
            del xs,data
        save('timings.pt',dict(timings=timings));status['STEADY_TIMING']='PASS'
        phase='MEMORY';remaining();torch.cuda.synchronize();memory('completed');emit('native_final',queries=native_queries())
        status['FP32_GATE']='GO'
    except BaseException as error:
        if phase in ('FP32_BACKWARD','GRADIENTS') and not isinstance(error,TimeoutError):status[phase]='FAIL'
        if isinstance(error,MemoryError) or ('torch' in locals() and isinstance(error,torch.OutOfMemoryError)):status['MEMORY']='FAIL'
        status['FP32_GATE']='PARTIAL' if isinstance(error,TimeoutError) else 'NO-GO'
        status['first_error']=dict(phase=phase,type=type(error).__name__,message=str(error));emit('error',**status['first_error'],traceback=traceback.format_exc())
    finally:
        if 'torch' in locals() and torch.cuda.is_initialized():
            try:
                torch.cuda.synchronize();memory('final_observation')
                if status['MEMORY']!='FAIL':status['MEMORY']='PASS'
            except BaseException as error:
                status['MEMORY']='FAIL';status['FP32_GATE']='NO-GO';emit('final_memory_error',type=type(error).__name__,message=str(error))
        status['elapsed_s']=time.monotonic()-started;prior.write(output/'WORKER_SUMMARY.json',status)
    return 0 if status['FP32_GATE']=='GO' else 2


def run(output):
    cfg=settings();dependency=verify_wheels()
    if dependency['installed_versions']!=cfg['expected_versions']:raise ValueError('Dependency version drift')
    cache_audit.verify_manifest(read(DESIGN/'PRESERVED_FILES.json')['sha256'])
    cache_audit.verify_manifest(read(ROOT/'experiments/FOUNDATION-KERNEL-MISSING-001/CACHE_REVIEW.json')['sha256'],cache_audit.OLD_CACHE)
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT):raise RuntimeError('Clean frozen Git required')
    review=read(DESIGN/'PRE_RUN_REVIEW.json')
    if review['status']!='PASS_PRE_RUN':raise RuntimeError('No exact-source approval')
    cache_audit.verify_manifest(review['source_sha256']);cache_audit.verify_manifest(read(DESIGN/'CACHE_SEED.json')['sha256'],PRIVATE_CACHE)
    if output.exists():raise FileExistsError('No overwrite/resume')
    with (RESULT/'CAMPAIGN_CLAIM.json').open('x') as f:
        json.dump(dict(pid=os.getpid(),output=str(output),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())),f);f.flush();os.fsync(f.fileno())
    s=Supervisor(output);summary=None
    env={**os.environ,**cfg['environment'],'TRITON_CACHE_DIR':str(PRIVATE_CACHE),'PYTHONDONTWRITEBYTECODE':'1','PYTHONUNBUFFERED':'1',
         'GENESIS_FP32_PARENT_PID':str(os.getpid()),'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
    def external(stage,final=False):
        for kind,fields in [('device','uuid,name,driver_version,memory.total,memory.used,memory.free'),('thermal','temperature.gpu,clocks.sm,clocks.mem,power.draw')]:
            values=s.execute(['/usr/lib/wsl/lib/nvidia-smi','--query-gpu='+fields,'--format=csv,noheader,nounits'],stage+'_'+kind,timeout=3,final=final)
            s.log('external',stage=stage,kind=kind,**values)
    try:
        prior.write(output/'metadata.json',dict(experiment=cfg['experiment'],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),git_dirty=False,
            source_sha256=review['source_sha256'],config=cfg,command=sys.argv,started_monotonic=s.started,
            environment={k:env[k] for k in (*cfg['environment'],'TRITON_CACHE_DIR','OMP_NUM_THREADS','MKL_NUM_THREADS')}))
        external('before')
        s.execute([sys.executable,__file__,'worker','--output',str(output),'--started',str(s.started)],'worker',env=env,monitor=lambda:external('during'),worker=True)
    except BaseException as error:s.fail(error)
    finally:
        try:external('after',final=True)
        except BaseException as error:s.fail(error);s.cleanup_errors.append('Final observation:'+repr(error))
        try:elapsed=s.finish(restore=False)
        except BaseException as error:s.fail(error);elapsed=time.monotonic()-s.started
        if (output/'WORKER_SUMMARY.json').exists():
            try:summary=read(output/'WORKER_SUMMARY.json')
            except BaseException as error:s.fail(error)
        summary=reconcile(summary,s.first_error,elapsed,s.cleanup_errors)
        prior.write(output/'WATCHDOG.json',dict(first_error=s.first_error,cleanup_errors=s.cleanup_errors,elapsed_s=elapsed,owned_remaining=sorted(s.owned)))
        prior.write(output/'SUMMARY.json',summary);summary['parent_elapsed_s']=time.monotonic()-s.started;prior.write(output/'SUMMARY.json',summary)
    print(json.dumps(summary,indent=2),flush=True);s.restore()
    return 0 if summary['FP32_GATE']=='GO' else 2


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['preflight','seed','run','worker']);p.add_argument('--output',type=Path);p.add_argument('--started',type=float);args=p.parse_args()
    if args.mode=='preflight':
        result,_=cpu_preflight();print(json.dumps(result,indent=2));return 0
    if args.mode=='seed':print(json.dumps(seed_cache(),indent=2));return 0
    if args.output is None:p.error('--output required')
    if args.mode=='run':return run(args.output.resolve())
    if args.started is None:p.error('--started required')
    return worker(args.output.resolve(),args.started)

if __name__=='__main__':raise SystemExit(main())
