"""BF16 qualification001; import is stdlib-only. GPU execution needs NEW approval."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
ENTRY_STARTED=time.monotonic()
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from tools import foundation_fp32_backward005 as parent
from tools import foundation_bf16_prepare001 as prep
from tools import foundation_eventlog_repair_proposal as eventlog
from tools.foundation_cuda_diagnostic import native_queries
from tools.foundation_kernel003 import verify_wheels,objective
from tools.foundation_kernel003_a001 import sample_memory,compare
legacy=parent.legacy
DESIGN=prep.DESIGN;RESULT=ROOT/'results/foundation_bf16_001';PRIVATE=prep.PRIVATE
STAGES=('CUDA_INTAKE','RECURRENT_FORWARD','CHUNK_FORWARD','STATE_CONTINUATION','CHUNK_BACKWARD','GRADIENTS','MEMORY','STEADY_TIMING','LOGGER_INTEGRATION','SUPERVISOR')
def settings():
    c=prep.read(DESIGN/'CONFIG.json')
    if c['experiment']!='FOUNDATION-BF16-001' or c['execution_authorized'] is not False:raise ValueError('Wrong prospective config')
    if c['memory_estimate_bytes']>c['max_additional_allocated_bytes']:raise MemoryError('Static memory estimate')
    return c

def initial_status():return dict({k:'NOT_TESTED' for k in STAGES},FP32='INHERITED_VALIDATED_005',BF16_GATE='PARTIAL',OVERALL_PRIMITIVE_GATE='PARTIAL')

def validate_inputs(xs,case=None):
    import torch
    shapes=[(1,64,2,32)]*3+[(1,64,2)]*2+[(1,2,32,32)]
    if len(xs)!=6:raise AssertionError('Missing input')
    for i,(x,shape) in enumerate(zip(xs,shapes)):
        if tuple(x.shape)!=shape or x.dtype!=(torch.bfloat16 if i<3 else torch.float32):raise AssertionError('Input dtype/shape contract')
        if not torch.isfinite(x).all():raise AssertionError('Input NaN/Inf')
    if not (xs[3]<0).all() or not ((xs[4]>0)&(xs[4]<2)).all() or xs[5].norm()==0:raise AssertionError('Gate/h0 contract')
    if not ((xs[3]>=-.05)&(xs[3]<=-.001)).all():raise AssertionError('log(alpha) range')
    if case is not None:
        upper={'unit':.9,'negative':1.9}[case]
        if not ((xs[4]>.1)&(xs[4]<upper)).all():raise AssertionError('Per-regime beta range')

def checked(actual,expected,tolerance,rel=None,dtype=None):
    import torch
    if actual is None:raise AssertionError('Missing gradient/tensor')
    if dtype is not None and actual.dtype!=dtype:raise AssertionError('Output/gradient dtype contract')
    r=compare(actual,expected,tolerance,rel)
    if not r['pass_']:raise AssertionError('Numerical mismatch: '+str(r))
    return r

def worker(output,started,backend=None):
    """Actual entry shared with CPU mocks; backend=None is the future CUDA path."""
    c=settings();status=initial_status();phase='CUDA_INTAKE';baseline=0
    if backend:status.update(execution_scope='CPU_MOCK_NOT_GPU',GPU_BF16='NOT_TESTED',OVERALL_PRIMITIVE_GATE='NOT_TESTED_CPU_MOCK')
    journal=legacy.WitnessJournal(output)
    def emit(stage,**kw):return journal(output/'events.jsonl','worker',stage,execution_scope='CPU_MOCK_NOT_GPU' if backend else 'GPU',**kw)
    def remaining():
        if time.monotonic()-started>=c['cooperative_s']:raise TimeoutError('Work deadline')
    def save(name,data):
        try:
            p=output/'witnesses'/name;p.parent.mkdir(parents=True,exist_ok=True)
            if p.exists():raise FileExistsError(p)
            torch.save(data,p);emit('witness',path=str(p.relative_to(output)),sha256=prep.sha(p))
        except BaseException as e:
            journal.failed('witness_save',e);raise
    def memory(where):return sample_memory(torch.cuda,emit,baseline,c,where)
    def comparison(label,a,b,tol,rel=None,dtype=None):
        r=checked(a,b,tol,rel,dtype);emit('comparison',label=label,**r)
        # Algebraic decomposition relative to actual quantized inputs. Original
        # input quantization is retained separately in CPU_REFERENCES.json.
        rounded=b.to(a.dtype).double();delta=a.double()-b.double()
        emit('rounding_decomposition',label=label,interface_rounding_max_abs=float((rounded-b.double()).abs().max()),
             residual_to_rounded_reference_max_abs=float((a.double()-rounded).abs().max()),total_max_abs=float(delta.abs().max()))
    try:
        import torch
        torch.set_num_threads(2)
        if backend is None:
            if str(os.getppid())!=os.environ.get('GENESIS_BF16_PARENT_PID') or os.getpgrp()!=os.getpid():raise RuntimeError('Owned worker required')
            torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
            torch.cuda.init()
        baseline=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats();free,total,_=memory('intake')
        native=backend.native() if backend else native_queries();props=torch.cuda.get_device_properties(0)
        emit('intake',native=native,name=props.name,uuid=str(props.uuid),sm=[props.major,props.minor],torch=str(torch.__version__),cuda_build=torch.version.cuda)
        for api in ('driver','runtime'):
            if native[api]['memory_status'] or native[api]['version_status'] or native[api]['free_bytes']<c['min_cuda_free_bytes']:raise RuntimeError('Native CUDA intake')
        if (props.major,props.minor)!=(8,9) or str(props.uuid).removeprefix('GPU-')!=c['expected_gpu_uuid'].removeprefix('GPU-') or '4050' not in props.name:raise RuntimeError('Wrong device')
        if str(torch.__version__)!=c['expected_runtime_torch']:raise RuntimeError('Torch version drift')
        if free<c['min_cuda_free_bytes']+c['max_additional_allocated_bytes']+128*2**20:raise MemoryError('Intake headroom')
        torch.cuda.set_per_process_memory_fraction((baseline+c['max_additional_allocated_bytes'])/total)
        status['CUDA_INTAKE']='PASS';emit('cuda_intake_verified')
        seen=set();compile_calls=[]
        if backend is None:
            deps=verify_wheels();emit('dependencies',**deps)
            if deps['installed_versions']!=c['expected_versions']:raise RuntimeError('Dependency drift')
            sys.path[:0]=[str(prep.DEPS/'fla-core'),str(prep.DEPS/'einops')]
            import triton
            import triton.compiler as compiler
            original_compile=compiler.compile;seed=prep.read(DESIGN/'CACHE_SEED.json');eligible={g['hash']:g for g in seed['groups']}
            def observed(*args,**kw):
                remaining();began=time.monotonic();compile_calls.append(began);emit('compiler_begin')
                try:
                    result=original_compile(*args,**kw);h=result.hash
                    import hashlib
                    digest=hashlib.sha256(result.asm['cubin']).hexdigest()
                    if h in eligible and digest!=eligible[h]['cubin_sha256']:raise ValueError('Inherited binary hash mismatch')
                    emit('compiler_return',hash=h,kernel=result.name,cubin_sha256=digest,seconds=time.monotonic()-began,
                         cache_status='EXACT_INHERITED_HIT' if h in eligible else 'NEW_REUSE' if h in seen else 'COLD_MISS')
                    seen.add(h);return result
                except BaseException as e:emit('compiler_error',type=type(e).__name__,message=str(e));raise
            compiler.compile=observed
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule,fused_recurrent_gated_delta_rule
            emit('backend',fla='0.6.0',triton=triton.__version__,path=sys.modules[chunk_gated_delta_rule.__module__].__file__)
            if triton.__version__!='3.7.1':raise RuntimeError('Triton drift')
            functions={'chunk':chunk_gated_delta_rule,'recurrent':fused_recurrent_gated_delta_rule}
        else:functions={key:backend.call for key in ('chunk','recurrent')}
        call_serial=0
        def call(kind,xs):
            nonlocal call_serial
            call_serial+=1
            remaining();kwargs=dict(q=xs[0].contiguous(),k=xs[1].contiguous(),v=xs[2].contiguous(),g=xs[3].contiguous(),beta=xs[4].contiguous(),
                initial_state=xs[5].contiguous(),scale=1.,output_final_state=True,state_v_first=False,
                use_qk_l2norm_in_kernel=False,use_beta_sigmoid_in_kernel=False,allow_neg_eigval=False)
            if kind=='chunk':kwargs['chunk_size']=64
            a,b=functions[kind](**kwargs);torch.cuda.synchronize()
            invalid=None
            if not isinstance(a,torch.Tensor) or not isinstance(b,torch.Tensor):invalid='Missing output/state'
            elif a.shape!=xs[2].shape or b.shape!=xs[5].shape or a.dtype!=torch.bfloat16 or b.dtype!=torch.float32:invalid='Output dtype/shape contract'
            elif not torch.isfinite(a).all() or not torch.isfinite(b).all():invalid='Output NaN/Inf'
            if invalid:
                error=AssertionError(invalid)
                try:save('errors/'+str(call_serial)+'_'+kind+'.pt',dict(reason=invalid,
                    output=a.detach().cpu() if isinstance(a,torch.Tensor) else a,state=b.detach().cpu() if isinstance(b,torch.Tensor) else b))
                except BaseException as logging_error:raise error from logging_error
                raise error
            return a,b
        for case in c['cases']:
            fixture=torch.load(DESIGN/('fixture_'+case+'.pt'),map_location='cpu',weights_only=True)
            validate_inputs(fixture['inputs'],case);previous=None
            for repeat in range(2):
                tag=case+'/repeat'+str(repeat);xs=[x.cuda().requires_grad_(True) for x in fixture['inputs']]
                memory(tag+'/inputs');phase='RECURRENT_FORWARD'
                with torch.no_grad():ro,rs=call('recurrent',xs)
                save(tag+'/recurrent.pt',dict(output=ro.cpu(),state=rs.cpu()))
                phase='STATE_CONTINUATION'
                with torch.no_grad():
                    prefix=[x[:,:32] for x in xs[:5]]+[xs[5]];po,ps=call('recurrent',prefix)
                    suffix=[x[:,32:] for x in xs[:5]]+[ps];so,ss=call('recurrent',suffix)
                comparison(tag+'/continuation/output',torch.cat([po,so],dim=1).cpu(),ro.cpu(),c['tolerances']['recurrent'])
                comparison(tag+'/continuation/state',ss.cpu(),rs.cpu(),c['tolerances']['state'])
                save(tag+'/continuation.pt',dict(prefix_output=po.cpu(),prefix_state=ps.cpu(),suffix_output=so.cpu(),state=ss.cpu()))
                phase='CHUNK_FORWARD';o,s=call('chunk',xs);save(tag+'/chunk.pt',dict(output=o.detach().cpu(),state=s.detach().cpu()))
                for oracle,ref in fixture['quantized'].items():
                    for kind,a,b in [('recurrent',ro,rs),('chunk',o,s)]:
                        comparison(tag+'/'+oracle+'/'+kind+'/output',a.detach().cpu(),ref['output'],c['tolerances'][kind])
                        comparison(tag+'/'+oracle+'/'+kind+'/state',b.detach().cpu(),ref['state'],c['tolerances']['state'])
                comparison(tag+'/chunk-vs-recurrent/state',s.detach().cpu(),rs.cpu(),c['tolerances']['state'])
                phase='CHUNK_BACKWARD';emit('backward_begin',tag=tag)
                grads=torch.autograd.grad(objective(o.float(),s),xs,allow_unused=False);torch.cuda.synchronize()
                phase='GRADIENTS'
                if len(grads)!=6:raise AssertionError('Missing gradients')
                host=[g.detach().cpu() for g in grads];save(tag+'/gradients.pt',dict(gradients=host));memory(tag+'/backward')
                for i,(name,g) in enumerate(zip(prep.NAMES,host)):
                    if not torch.isfinite(g).all() or g.double().norm()==0:raise AssertionError('NaN/Inf/zero gradient')
                    emit('gradient_norm',tag=tag,name=name,norm=float(g.double().norm()))
                    for oracle,ref in fixture['quantized'].items():
                        comparison(tag+'/'+oracle+'/'+name,g,ref['gradients'][i],c['tolerances']['gradient'],c['gradient_relative_l2_limit'],fixture['inputs'][i].dtype)
                if previous is not None:
                    for i,(g,p) in enumerate(zip(host,previous)):comparison(tag+'/repeat/'+prep.NAMES[i],g,p,c['tolerances']['gradient'],c['gradient_relative_l2_limit'])
                    emit('repeatability',case=case,bitwise_equal=all(torch.equal(a,b) for a,b in zip(host,previous)))
                previous=host;emit('gradient_pass',case=case,repeat=repeat)
                del xs,o,s,grads
        for stage in ('RECURRENT_FORWARD','CHUNK_FORWARD','STATE_CONTINUATION','CHUNK_BACKWARD','GRADIENTS'):status[stage]='PASS'
        phase='MEMORY';memory('correctness_completed')
        phase='STEADY_TIMING'
        timings=[]
        for case in c['cases']:
            fixture=torch.load(DESIGN/('fixture_'+case+'.pt'),map_location='cpu',weights_only=True);xs=[x.cuda() for x in fixture['inputs']]
            for op in ('recurrent_forward','chunk_forward','chunk_backward'):
                def measure():
                    remaining()
                    if op=='chunk_backward':
                        z=[x.detach().requires_grad_(True) for x in xs];a,b=call('chunk',z);loss=objective(a.float(),b)
                    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize();t=time.monotonic();start.record()
                    if op=='chunk_backward':torch.autograd.grad(loss,z)
                    else:
                        with torch.no_grad():call(op.split('_')[0],xs)
                    end.record();torch.cuda.synchronize();return dict(gpu_ms=start.elapsed_time(end),wall_s=time.monotonic()-t)
                for _ in range(2):measure()
                count=len(compile_calls);samples=[measure() for _ in range(5)]
                if len(compile_calls)!=count:raise RuntimeError('Compiler call during steady timing')
                timings.append(dict(case=case,operation=op,samples=samples));emit('timing',**timings[-1]);memory('timing/'+case+'/'+op)
        save('timings.pt',dict(timings=timings));status['STEADY_TIMING']='PASS'
        phase='MEMORY';remaining();memory('completed');final=backend.native() if backend else native_queries();emit('native_final',queries=final)
        for api in ('driver','runtime'):
            if final[api]['memory_status'] or final[api]['free_bytes']<c['min_cuda_free_bytes']:raise MemoryError('Final native CUDA memory')
        # All tensor references leave worker frame before finalization snapshots.
        status['MEMORY']='PASS';status['LOGGER_INTEGRATION']='PASS';status['BF16_GATE']='GO'
    except BaseException as e:
        status['first_error']=dict(phase=phase,type=type(e).__name__,message=str(e),traceback=traceback.format_exc())
        status['BF16_GATE']='PARTIAL' if isinstance(e,TimeoutError) else 'NO-GO'
        if phase in status and not isinstance(e,TimeoutError):status[phase]='FAIL'
        if isinstance(e,MemoryError) or ('torch' in locals() and isinstance(e,torch.OutOfMemoryError)):status['MEMORY']='FAIL'
        if journal.failure:status['LOGGER_INTEGRATION']='HARNESS_LOGGING_FAIL'
        try:emit('error',**status['first_error'])
        except BaseException:pass
    finally:
        try:
            if 'torch' in locals():memory('final_observation')
        except BaseException as e:
            status.setdefault('first_error',dict(phase='MEMORY',type=type(e).__name__,message=str(e)))
            status.update(MEMORY='FAIL',BF16_GATE='NO-GO')
        try:legacy.snapshot(output/'WORKER_SUMMARY.json',status)
        except BaseException as e:
            journal.failed('summary_save',e);os.write(2,('HARNESS_LOGGING_FAIL '+repr(e)).encode());return 2
    return 0 if status['BF16_GATE']=='GO' else 2

def reconcile(status,events,error,elapsed,cleanup_errors,telemetry):
    result=dict(status or initial_status());cfg=settings()
    gradients=[e for e in events if e.get('stage')=='gradient_pass']
    timings=[e for e in events if e.get('stage')=='timing']
    observed_final=any(e.get('stage')=='allocator_bytes' and e.get('where')=='final_observation' for e in events)
    if result.get('MEMORY')=='PASS' and not observed_final:result['MEMORY']='PARTIAL'
    result['SUPERVISOR']='FAIL' if cleanup_errors else 'PASS' if not error else 'PARTIAL'
    failed=result.get('BF16_GATE')=='NO-GO' or any(result.get(k) in ('FAIL','HARNESS_LOGGING_FAIL') for k in STAGES)
    comparisons=[e for e in events if e.get('stage')=='comparison']
    witnesses=[e for e in events if e.get('stage')=='witness']
    complete=(len(gradients)==4 and {(x['case'],x['repeat']) for x in gradients}=={(c,i) for c in cfg['cases'] for i in range(2)}
              and len(timings)==6 and {(x['case'],x['operation']) for x in timings}=={(c,op) for c in cfg['cases'] for op in ('recurrent_forward','chunk_forward','chunk_backward')}
              and all(len(t['samples'])==5 for t in timings)
              and len(comparisons)==104 and all(e['pass_'] and e['finite'] for e in comparisons)
              and len(witnesses)==17 and len({e['path'] for e in witnesses})==17 and observed_final)
    qualified=complete and all(result.get(k)=='PASS' for k in STAGES) and not error and not cleanup_errors and elapsed<cfg['budget_s']
    result.update(BF16_GATE='NO-GO' if failed else 'GO' if qualified else 'PARTIAL',OVERALL_PRIMITIVE_GATE='GO' if qualified else 'PARTIAL',
        parent_first_error=error,whole_elapsed_s=elapsed,cleanup_errors=list(cleanup_errors),
        TELEMETRY_COMPLETENESS='PARTIAL' if telemetry else 'UNAVAILABLE',telemetry_results=telemetry)
    if any(e.get('execution_scope')=='CPU_MOCK_NOT_GPU' for e in events):
        result.update(execution_scope='CPU_MOCK_NOT_GPU',OVERALL_PRIMITIVE_GATE='NOT_TESTED_CPU_MOCK',GPU_BF16='NOT_TESTED')
    return result

def verify_approval(path):
    if path is None:raise PermissionError('EXECUTION_NOT_AUTHORIZED')
    path=Path(path).resolve()
    for directory in (ROOT,PRIVATE):
        if path.is_relative_to(directory):raise PermissionError('Owner record must be external')
    c=settings();a=prep.read(path);m=prep.read(DESIGN/'EXECUTION_MANIFEST.json');r=prep.read(DESIGN/'PRE_RUN_REVIEW.json')
    expected=dict(experiment=c['experiment'],decision='AUTHORIZE_ONE_GPU_CAMPAIGN',execution_manifest_sha256=prep.sha(DESIGN/'EXECUTION_MANIFEST.json'),
        max_campaigns=1,**{k:c[k] for k in ('budget_s','work_s','cleanup_s','max_additional_allocated_bytes','min_cuda_free_bytes')})
    if any(a.get(k)!=v for k,v in expected.items()) or not a.get('owner_instruction'):raise PermissionError('Approval binding/limits mismatch')
    if r['status']!='PASS_PRE_RUN' or m['pre_run_review_sha256']!=prep.sha(DESIGN/'PRE_RUN_REVIEW.json') or r['source_map_sha256']!=prep.sha(DESIGN/'SOURCE_SHA256.json'):raise PermissionError('Source-bound review absent')
    if m['source_map_sha256']!=prep.sha(DESIGN/'SOURCE_SHA256.json'):raise PermissionError('Manifest/source mismatch')
    return a

def verify_frozen(phase='preparation'):
    prep.verify(prep.read(DESIGN/'SOURCE_SHA256.json')['sha256'])
    prep.verify(prep.read(DESIGN/'PRESERVED_FILES.json')['sha256'])
    seed=prep.read(DESIGN/'CACHE_SEED.json');prep.verify(seed['source_sha256'],Path(seed['source_cache']))
    prep.verify(seed['sha256'],PRIVATE)
    if phase=='preparation' and {str(p.relative_to(PRIVATE)) for p in PRIVATE.rglob('*') if p.is_file()}!=set(seed['sha256']):raise ValueError('Pre-run cache membership changed')
    if phase not in ('preparation','post-run'):raise ValueError('Unknown verification phase')
    return True

def finalize(supervisor,output,started):
    failures=[];status=None;events=[]
    try:supervisor.finish(restore=False)
    except BaseException as e:supervisor.fail(e);failures.append(parent.emergency_record(supervisor,'finish',e))
    parent.settle_or_terminal(supervisor)
    try:
        if (output/'WORKER_SUMMARY.json').exists():status=prep.read(output/'WORKER_SUMMARY.json')
        events=legacy.events_at(output)
        for e in events:
            if e['stage']=='witness':
                p=(output/e['path']).resolve();p.relative_to((output/'witnesses').resolve())
                if prep.sha(p)!=e['sha256']:raise legacy.JournalFailure('Saved witness SHA mismatch')
        result=reconcile(status,events,supervisor.first_error,time.monotonic()-started,supervisor.cleanup_errors,supervisor.telemetry_records)
    except BaseException as e:
        supervisor.fail(e);failures.append(parent.emergency_record(supervisor,'reconcile',e));result=initial_status()
    for name in ('WATCHDOG.json','SUMMARY.json'):
        if failures:result.update(LOGGER_INTEGRATION='HARNESS_LOGGING_FAIL',BF16_GATE='NO-GO',OVERALL_PRIMITIVE_GATE='PARTIAL',finalization_failures=failures,parent_first_error=supervisor.first_error)
        data=dict(first_error=supervisor.first_error,owned_remaining=sorted(supervisor.owned),cleanup_errors=supervisor.cleanup_errors,
                  whole_elapsed_s=time.monotonic()-started,finalization_failures=failures) if name=='WATCHDOG.json' else result
        try:legacy.snapshot(output/name,data)
        except BaseException as e:
            supervisor.fail(e);failures.append(parent.emergency_record(supervisor,name,e))
    if failures:result.update(LOGGER_INTEGRATION='HARNESS_LOGGING_FAIL',BF16_GATE='NO-GO',OVERALL_PRIMITIVE_GATE='PARTIAL',finalization_failures=failures,parent_first_error=supervisor.first_error)
    return result

def run(output,authorization):
    legacy.require_single_thread();c=settings();approval=verify_approval(authorization)
    if output!=(RESULT/'run001').resolve():raise ValueError('Only canonical run001')
    if output.exists() or (RESULT/'CAMPAIGN_CLAIM.json').exists():raise FileExistsError('Consumed claim/output: no retry/resume')
    s=parent.Supervisor(output,budget=c['budget_s'],work=c['work_s'],cleanup=c['cleanup_s'],campaign_started=ENTRY_STARTED)
    result=None
    try:
        verify_frozen();dep=verify_wheels()
        if dep['installed_versions']!=c['expected_versions']:raise RuntimeError('Dependencies changed')
        if parent.cache_audit.dependencies()!=prep.read(DESIGN/'DEPENDENCY_REVIEW.json'):raise RuntimeError('Static dependency/source RECORD drift')
        review=prep.read(DESIGN/'PRE_RUN_REVIEW.json')
        subprocess.run(['git','merge-base','--is-ancestor',review['source_commit'],'HEAD'],cwd=ROOT,check=True,timeout=3)
        dirty=subprocess.check_output(['git','status','--porcelain','-z','--untracked-files=all'],cwd=ROOT,timeout=3).decode().strip('\0').split('\0')
        allowed={'?? '+str((output/n).relative_to(ROOT)) for n in ('parent.jsonl','HARD_DEADLINE.jsonl')}
        if any(x and x not in allowed for x in dirty):raise RuntimeError('Dirty frozen workspace')
        head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True,timeout=3).strip()
        claim=dict(experiment=c['experiment'],git_commit=head,authorization_sha256=prep.sha(authorization),pid=os.getpid(),output=str(output))
        with (RESULT/'CAMPAIGN_CLAIM.json').open('x') as f:json.dump(claim,f);f.flush();os.fsync(f.fileno())
        env={**os.environ,**c['environment'],'TRITON_CACHE_DIR':str(PRIVATE),'GENESIS_BF16_PARENT_PID':str(os.getpid()),
             'GENESIS_BF16_AUTHORIZATION':str(Path(authorization).resolve()),'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','PYTHONDONTWRITEBYTECODE':'1'}
        legacy.snapshot(output/'metadata.json',dict(experiment=c['experiment'],git_commit=head,config=c,authorization=approval,
            source_map_sha256=prep.sha(DESIGN/'SOURCE_SHA256.json'),git_frozen_inputs_clean=True,owned_startup_entries=dirty,
            command_line=sys.argv,started_monotonic=ENTRY_STARTED,environment={k:env[k] for k in (*c['environment'],'TRITON_CACHE_DIR')}))
        s.execute([sys.executable,'-B',__file__,'worker','--output',str(output),'--started',str(ENTRY_STARTED)],'worker',env=env,worker=True)
    except BaseException as e:s.fail(e)
    finally:
        try:
            if s.worker_started:
                s.telemetry('uuid,name,driver_version,memory.total,memory.free','device',timeout=3)
                s.telemetry('temperature.gpu,clocks.sm,clocks.mem,power.draw','thermal',timeout=3)
        except BaseException as e:s.fail(e)
        try:result=finalize(s,output,ENTRY_STARTED);print(json.dumps(result,indent=2))
        finally:parent.settle_or_terminal(s);s.restore()
    return 0 if result and result['BF16_GATE']=='GO' else 2

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['run','worker','cpu-mock-worker'])
    p.add_argument('--output',required=True,type=Path);p.add_argument('--authorization',type=Path);p.add_argument('--started',type=float)
    a=p.parse_args()
    if a.mode=='run':return run(a.output.resolve(),a.authorization)
    if a.started is None:p.error('--started required')
    if a.mode=='cpu-mock-worker':
        from tools.foundation_bf16_mock001 import execute
        return execute(a.output.resolve(),a.started)
    verify_approval(os.environ.get('GENESIS_BF16_AUTHORIZATION'))
    return worker(a.output.resolve(),a.started)
if __name__=='__main__':raise SystemExit(main())
