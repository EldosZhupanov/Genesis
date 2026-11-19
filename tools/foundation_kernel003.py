"""Prospective operator qualification. CPU preflight, then ONE watched GPU child.

No FLA/Triton import outside worker; no models, optimizer or training here.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
EXP = ROOT / 'experiments/FOUNDATION-KERNEL-003'
DEPS = Path('/home/eldos/.cache/genesis/foundation_kernel_003_deps')
NAMES = ('q', 'k', 'v', 'g', 'beta', 'h0')
STATUSES = ('CUDA_EXECUTION', 'FLA_IMPORT', 'RECURRENT_KERNEL', 'CHUNK_KERNEL', 'GRADIENTS', 'BF16')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')


def config():
    return json.loads((EXP / 'CONFIG.json').read_text())


def memory_estimate(T, itemsize):
    # Conservative explicitly modelled FP32 copies, adjoints, chunk workspaces.
    qkv = 3 * T * 2 * 32 * itemsize
    gates = 2 * T * 2 * 4
    states = 2 * 2 * 32 * 32 * 4
    outputs = T * 2 * 32 * itemsize
    payload = qkv + gates + states + outputs
    fp32_vectors = 40 * T * 2 * 32 * 4
    triangular = 12 * T * 2 * 64 * 4
    chunk_states = 8 * ((T + 63) // 64) * 2 * 32 * 32 * 4
    return dict(T=T, qkv_itemsize=itemsize, payload_bytes=payload,
                modelled_workspace_adjoint_bytes=fp32_vectors + triangular + chunk_states,
                triton_autotune_l2_flush_bytes=256 * 2**20,
                allocator_autotune_reserve_bytes=128 * 2**20,
                estimated_allocated_bound_bytes=payload + fp32_vectors + triangular + chunk_states + 384 * 2**20)


def require_ready_contract():
    """No GPU API/import may precede a passed prospective memory design gate."""
    cfg = config()
    estimates = [memory_estimate(t,d) for t in cfg['T'] for d in (2,4)]
    if cfg.get('execution_authorized') is not True or any(
        x['estimated_allocated_bound_bytes'] > cfg['max_additional_allocated_bytes'] for x in estimates
    ):
        raise RuntimeError('BLOCKED_STATIC_MEMORY: default Triton autotune L2 buffer is 256MiB; '
                           'new prospective memory contract required before GPU execution')


def reconcile(summary, watch):
    """Never accept a worker GO after watchdog/external observation failure."""
    if watch.get('exit_code') != 0 or watch.get('SIGTERM') or watch.get('SIGKILL') or watch.get('elapsed_s',301)>300 or watch.get('external_error'):
        if summary.get('OVERALL_KERNEL_GATE')=='GO':
            summary['OVERALL_KERNEL_GATE']='PARTIAL'
        summary['parent_reconciliation']='INCOMPLETE_OR_FAILED; see WATCHDOG.json'
    return summary


def cases():
    for dtype in ('fp32', 'bf16'):
        for T in (16, 64, 128, 256):
            for regime in ('unit', 'negative'):
                for state in ('zero', 'nonzero'):
                    yield dict(id=f'{dtype}_T{T}_{regime}_{state}', dtype=dtype, T=T,
                               regime=regime, state=state,
                               gradient=(T == 64 and state == 'nonzero'))


def inputs(case):
    import torch
    gen = torch.Generator().manual_seed(33000 + case['T'] + (1000 if case['regime'] == 'negative' else 0))
    shape = (1, case['T'], 2, 32)
    def randn(s):
        return torch.randn(s, generator=gen, dtype=torch.float64)
    q, k = [torch.nn.functional.normalize(randn(shape), dim=-1) for _ in range(2)]
    v = randn(shape) * .25
    g = -(torch.rand((1, case['T'], 2), generator=gen, dtype=torch.float64) * .049 + .001)
    beta = .1 + torch.rand(g.shape, generator=gen, dtype=torch.float64) * (1.8 if case['regime'] == 'negative' else .8)
    h0 = randn((1, 2, 32, 32)) * (.05 if case['state'] == 'nonzero' else 0)
    dt = torch.float32 if case['dtype'] == 'fp32' else torch.bfloat16
    return [x.to(dt if i < 3 else torch.float32) for i, x in enumerate((q, k, v, g, beta, h0))]


def objective(o, s):
    # Nonzero cotangents for output AND final state, shared with CPU oracle.
    return o.square().sum() / o.numel() + s.square().sum() / s.numel()


def error_metrics(actual, expected, tolerance):
    import torch
    a, e = actual.double(), expected.double()
    finite = bool(torch.isfinite(a).all() and torch.isfinite(e).all())
    diff = (a-e).abs()
    allowed = tolerance['atol'] + tolerance['rtol'] * e.abs()
    return dict(pass_=finite and bool((diff <= allowed).all()), finite=finite,
                max_abs=float(diff.max()), relative_l2=float(torch.linalg.vector_norm(a-e) /
                   torch.linalg.vector_norm(e).clamp_min(1e-30)),
                max_tolerance_ratio=float((diff/allowed.clamp_min(1e-300)).max()))


def preflight():
    import torch
    from genesis.foundation_gdn import scan, triangular_chunk
    torch.set_num_threads(2)
    dest = EXP / 'preflight'
    dest.mkdir(exist_ok=False)
    records = []
    for case in cases():
        xs = inputs(case)
        double = [x.double().requires_grad_(case['gradient']) for x in xs]
        o, s = scan(*double)
        oc, sc = triangular_chunk(*double, chunk_size=16)
        assert torch.allclose(o, oc, atol=1e-10, rtol=1e-9)
        assert torch.allclose(s, sc, atol=1e-10, rtol=1e-9)
        data = dict(case=case, inputs=xs, output=o.detach(), state=s.detach())
        if case['gradient']:
            grads = torch.autograd.grad(objective(o, s), double)
            other = torch.autograd.grad(objective(oc, sc), double)
            assert all(torch.allclose(a, b, atol=1e-10, rtol=1e-8) for a, b in zip(grads, other))
            data['gradients'] = [x.detach() for x in grads]
        path = dest / (case['id'] + '.pt')
        torch.save(data, path)
        records.append(dict(**case, sha256=sha(path)))
    write(dest / 'INDEX.json', dict(status='CPU_PREFLIGHT_PASS', cases=records,
          memory_estimates=[memory_estimate(t, d) for t in (16,64,128,256) for d in (4,2)],
          torch=torch.__version__, cpu_threads=2, oracle='existing scan and independent triangular_chunk; FP64'))
    print('CPU_PREFLIGHT_PASS', len(records), flush=True)


def verify_wheels():
    import base64
    import csv
    import io
    import zipfile
    # Intake schema retained in dependency record; exact expected wheel hashes are fixed here.
    packages = [('fla-core', 'fla_core-0.6.0-py3-none-any.whl',
                 'b0708b70e0b119cd58a0a5146ea56cb175cef6ed969d8ac60267e3e077ce3ebd'),
                ('einops', 'einops-0.8.2-py3-none-any.whl',
                 '54058201ac7087911181bfec4af6091bb59380360f069276601256a76af08193')]
    results = []
    for directory, filename, digest in packages:
        path = DEPS / filename
        assert sha(path) == digest, filename
        with zipfile.ZipFile(path) as archive:
            record = next(n for n in archive.namelist() if n.endswith('.dist-info/RECORD'))
            checked = 0
            for name, expected, size in csv.reader(io.StringIO(archive.read(record).decode())):
                assert not Path(name).is_absolute() and '..' not in Path(name).parts
                payload = archive.read(name)
                assert (DEPS / directory / name).read_bytes() == payload, name
                if expected:
                    algo, value = expected.split('=', 1)
                    assert algo == 'sha256'
                    assert base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).decode().rstrip('=') == value
                    assert len(payload) == int(size)
                checked += 1
            # Reject unreviewed added importable files in extracted package.
            actual = {str(p.relative_to(DEPS/directory)) for p in (DEPS/directory).rglob('*')
                      if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}
            assert actual == set(archive.namelist()), 'Unexpected extracted dependency files'
        results.append(dict(package=directory, sha256=digest, records=checked))
    return dict(packages=results, original_intake_sha256=sha(ROOT / 'experiments/FOUNDATION-ENGINEERING-001/DEPENDENCIES_INTAKE.json'),
                installed_versions={n: importlib.metadata.version(n) for n in ('torch','triton','numpy')})


def worker(output, started):
    require_ready_contract()
    from tools.foundation_cuda_diagnostic import append, native_queries
    status = {k: 'NOT_TESTED' for k in STATUSES}
    status.update(MEMORY_BUDGET='PASS', OVERALL_KERNEL_GATE='PARTIAL')
    phase = 'CUDA_EXECUTION'
    cfg = config()
    def emit(stage, **data):
        append(output/'events.jsonl', 'gpu_worker', stage, **data)
    def remaining():
        if time.monotonic()-started > 280:
            raise TimeoutError('Cooperative280s cutoff; no further kernels')
    try:
        import torch
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        emit('torch_imported', version=torch.__version__, cuda_build=torch.version.cuda)
        torch.cuda.init()
        baseline = torch.cuda.memory_allocated()
        def memory(stage):
            free, total = torch.cuda.mem_get_info()
            peak = torch.cuda.max_memory_allocated()
            emit('memory', at=stage, free_bytes=free, total_bytes=total,
                 allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved(),
                 peak_allocated_bytes=peak, peak_reserved_bytes=torch.cuda.max_memory_reserved(), baseline_bytes=baseline)
            # Journal above is durable before decisions, including OOM/threshold failure.
            if free < cfg['min_cuda_free_bytes'] or peak-baseline > cfg['max_additional_allocated_bytes']:
                status['MEMORY_BUDGET'] = 'FAIL'
                raise MemoryError('Primitive memory contract exceeded')
            remaining()
        memory('intake')
        props = torch.cuda.get_device_properties(0)
        emit('environment', gpu=str(props), uuid=str(props.uuid), capability=[props.major,props.minor],
             native=native_queries(), python=sys.version)
        assert (props.major,props.minor) == (8,9), 'This protocol qualifies SM89 only'
        # Additional allocator limit, not a claim to cap non-PyTorch driver allocations.
        torch.cuda.set_per_process_memory_fraction((baseline + cfg['max_additional_allocated_bytes'])/props.total_memory)
        x = torch.ones((1,2,16,32), device='cuda')
        torch.cuda.synchronize()
        emit('allocation_pass', shape=list(x.shape))
        o = torch.nn.functional.scaled_dot_product_attention(x,x,x,is_causal=True)
        torch.cuda.synchronize()
        assert torch.isfinite(o).all()
        status['CUDA_EXECUTION'] = 'PASS'
        memory('SDPA_smoke')
        del x, o
        phase = 'FLA_IMPORT'
        dep = verify_wheels()
        assert dep['installed_versions']['torch'] == '2.13.0'
        assert dep['installed_versions']['triton'] == '3.7.1'
        emit('dependencies_verified', **dep)
        sys.path[:0] = [str(DEPS/'fla-core'), str(DEPS/'einops')]
        before = time.monotonic()
        import triton
        import fla
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
        emit('FLA_imported', seconds=time.monotonic()-before, fla_file=fla.__file__, triton=triton.__version__,
             chunk_file=sys.modules['fla.ops.gated_delta_rule.chunk'].__file__,
             recurrent_file=sys.modules['fla.ops.gated_delta_rule.fused_recurrent'].__file__)
        status['FLA_IMPORT'] = 'PASS'
        functions = dict(recurrent=fused_recurrent_gated_delta_rule, chunk=chunk_gated_delta_rule)
        # Compiler instrumentation is observational; no kernel source/algorithm modification.
        import triton.compiler as triton_compiler
        original_compile = triton_compiler.compile
        def observed_compile(*args, **kwargs):
            t = time.monotonic()
            try:
                return original_compile(*args, **kwargs)
            finally:
                emit('compiler_call', seconds=time.monotonic()-t)
        triton_compiler.compile = observed_compile
        def call(kind, xs, final=True):
            remaining()
            return functions[kind](q=xs[0].contiguous(),k=xs[1].contiguous(),v=xs[2].contiguous(),
                g=xs[3].contiguous(),beta=xs[4].contiguous(),initial_state=xs[5].contiguous(),
                scale=1.,output_final_state=final,state_v_first=False,
                use_qk_l2norm_in_kernel=False,use_beta_sigmoid_in_kernel=False,
                allow_neg_eigval=False,**({'chunk_size':64} if kind=='chunk' else {}))
        def checked(label, actual, expected, tol):
            report = error_metrics(actual.detach().cpu(), expected, tol)
            emit('comparison', label=label, **report)
            if not report['pass_']:
                raise AssertionError('Numerical mismatch: '+label)
        all_cases = list(cases())
        for dtype in ('fp32','bf16'):
            for kind in ('recurrent','chunk'):
                phase = 'RECURRENT_KERNEL' if kind=='recurrent' else 'CHUNK_KERNEL'
                for case in [c for c in all_cases if c['dtype']==dtype]:
                    data = torch.load(EXP/'preflight'/(case['id']+'.pt'), weights_only=True)
                    xs = [x.cuda() for x in data['inputs']]
                    tol = cfg['tolerances'][dtype][kind]
                    before = time.monotonic()
                    with torch.no_grad():
                        got, state = call(kind, xs)
                        torch.cuda.synchronize()
                        first_s = time.monotonic()-before
                        # Save actual outputs before correctness decisions, including failures.
                        witness = dict(case=case, kind=kind, output=got.cpu(), state=state.cpu(), first_call_s=first_s)
                        torch.save(witness, output/(case['id']+'_'+kind+'.pt'))
                        memory(case['id']+'/'+kind)
                        checked(case['id']+'/'+kind+'/output', got, data['output'], tol)
                        checked(case['id']+'/'+kind+'/state', state, data['state'], tol)
                        if kind=='chunk':
                            recurrent=torch.load(output/(case['id']+'_recurrent.pt'),weights_only=True)
                            checked(case['id']+'/chunk_vs_recurrent',got,recurrent['output'],tol)
                            del recurrent
                        # Split continuation for every case, including partial chunks.
                        cut = case['T']//2
                        left = [t[:,:cut] for t in xs[:5]]+[xs[5]]
                        a, h = call(kind, left)
                        right = [t[:,cut:] for t in xs[:5]]+[h]
                        b, h = call(kind, right)
                        witness.update(split_output=torch.cat((a,b),dim=1).cpu(),split_state=h.cpu())
                        torch.save(witness, output/(case['id']+'_'+kind+'.pt'))
                        checked(case['id']+'/'+kind+'/continuation', torch.cat((a,b),dim=1), data['output'],tol)
                        checked(case['id']+'/'+kind+'/continuation_state',h,data['state'],tol)
                        if case['T']==16:
                            h=xs[5]; token=[]
                            for t in range(case['T']):
                                ot,h=call('recurrent',[x[:,t:t+1] for x in xs[:5]]+[h]);token.append(ot)
                            witness.update(token_output=torch.cat(token,1).cpu(),token_state=h.cpu())
                            # Causality: alter only suffix, compare unchanged prefix.
                            changed=[x.clone() for x in xs]
                            changed[2][:,cut:] *= -3
                            altered,_=call(kind,changed)
                            repeated,_=call(kind,xs)
                            _, absent=call(kind,xs,final=False)
                            assert absent is None
                            witness.update(altered_output=altered.cpu(),repeated_output=repeated.cpu())
                            torch.save(witness,output/(case['id']+'_'+kind+'.pt'))
                            checked(case['id']+'/'+kind+'/token',torch.cat(token,1),data['output'],tol)
                            checked(case['id']+'/'+kind+'/token_state',h,data['state'],tol)
                            checked(case['id']+'/'+kind+'/causality',altered[:,:cut],got[:,:cut].cpu(),tol)
                            checked(case['id']+'/'+kind+'/repeat',repeated,got.cpu(),dict(atol=0.,rtol=0.))
                        emit('case_pass',case=case,kind=kind,first_call_s=first_s)
                    del xs,got,state,a,b,h,data,witness
                status[phase] = 'PASS' if dtype=='bf16' else 'NOT_TESTED'
                emit('matrix_pass',dtype=dtype,kind=kind)
            phase = 'GRADIENTS'
            for case in [c for c in all_cases if c['dtype']==dtype and c['gradient']]:
                data=torch.load(EXP/'preflight'/(case['id']+'.pt'),weights_only=True)
                xs=[x.cuda().requires_grad_(True) for x in data['inputs']]
                before=time.monotonic()
                o,s=call('chunk',xs)
                grads=torch.autograd.grad(objective(o.float(),s),xs)
                torch.cuda.synchronize()
                torch.save(dict(case=case,gradients=[x.cpu() for x in grads]),output/(case['id']+'_grads.pt'))
                memory(case['id']+'/gradients')
                for name,actual,expected in zip(NAMES,grads,data['gradients']):
                    checked(case['id']+'/grad/'+name,actual,expected,cfg['tolerances'][dtype]['gradient'])
                emit('gradient_pass',case=case,first_forward_backward_s=time.monotonic()-before)
                del xs,o,s,grads,data
            if dtype=='fp32':
                # FP32 completeness is retained if BF16 later fails.
                status.update(RECURRENT_KERNEL='PASS',CHUNK_KERNEL='PASS',GRADIENTS='PASS')
            else:
                status['BF16']='PASS'
        phase='PERFORMANCE'
        # Timings are host-delivered synchronized operations, not isolated device events.
        for dtype in ('fp32','bf16'):
            for T in (16,64,128,256):
                case=next(c for c in all_cases if c['dtype']==dtype and c['T']==T and c['regime']=='negative' and c['state']=='nonzero')
                data=torch.load(EXP/'preflight'/(case['id']+'.pt'),weights_only=True)
                xs=[x.cuda() for x in data['inputs']]
                def backward():
                    z=[x.detach().requires_grad_(True) for x in xs]
                    o,s=call('chunk',z)
                    # Forward complete before timing backward alone.
                    torch.cuda.synchronize(); t=time.monotonic()
                    torch.autograd.grad(objective(o.float(),s),z)
                    torch.cuda.synchronize()
                    return time.monotonic()-t
                with torch.no_grad():
                    for kind in ('recurrent','chunk'):
                        for _ in range(2):call(kind,xs)
                        torch.cuda.synchronize()
                        samples=[]
                        for _ in range(5):
                            t=time.monotonic();o,s=call(kind,xs);torch.cuda.synchronize();samples.append(time.monotonic()-t)
                        emit('timing',case=case,operation=kind+'_forward',samples_s=samples)
                    one=[x[:,:1] for x in xs[:5]]+[xs[5]]
                    call('recurrent',one);torch.cuda.synchronize()
                    samples=[]
                    for _ in range(5):
                        t=time.monotonic();call('recurrent',one);torch.cuda.synchronize();samples.append(time.monotonic()-t)
                    emit('timing',case=case,operation='recurrent_step',samples_s=samples)
                    samples=[]
                    for _ in range(5):
                        t=time.monotonic();s.cpu();torch.cuda.synchronize();samples.append(time.monotonic()-t)
                    emit('timing',case=case,operation='state_device_to_host',samples_s=samples)
                backward() # warmup; additional first backward compilations may occur by T
                emit('timing',case=case,operation='chunk_backward',samples_s=[backward() for _ in range(5)])
                memory(case['id']+'/performance')
                del xs,data,o,s
        status['OVERALL_KERNEL_GATE']='GO'
        emit('completed')
        returncode=0
    except BaseException as error:
        if phase in status:status[phase]='FAIL'
        if isinstance(error,torch.OutOfMemoryError if 'torch' in locals() else MemoryError):
            status['MEMORY_BUDGET']='FAIL'
        status['OVERALL_KERNEL_GATE']='NO-GO' if not isinstance(error,TimeoutError) else 'PARTIAL'
        emit('error',phase=phase,error_type=type(error).__name__,message=str(error),traceback=traceback.format_exc())
        status['error']=dict(phase=phase,type=type(error).__name__,message=str(error))
        if 'case' in locals() and case['dtype']=='bf16':status['BF16']='FAIL'
        returncode=2
    finally:
        if 'torch' in locals() and torch.cuda.is_initialized():
            try:memory('final')
            except BaseException as e:
                emit('final_memory_error',message=repr(e))
                status['OVERALL_KERNEL_GATE']='PARTIAL' if isinstance(e,TimeoutError) else 'NO-GO'
                status['MEMORY_BUDGET']='FAIL'
                returncode=2
        status['elapsed_s']=time.monotonic()-started
        write(output/'SUMMARY.json',status)
    return returncode


def run(output):
    require_ready_contract()
    from tools.foundation_cuda_diagnostic import append,external,kill_owned_group
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT):
        raise RuntimeError('Commit prospective protocol/source/preflight before the only GPU run')
    dependency=verify_wheels()
    output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    def remaining():
        return max(.1,298-(time.monotonic()-started))
    env={**os.environ,**config()['environment'],'TRITON_CACHE_DIR':str(output/'triton_cache'),
         'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
    tracked=subprocess.check_output(['git','ls-files'],cwd=ROOT).decode().splitlines()
    write(output/'metadata.json',dict(git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip(),
         command=sys.argv,dependencies=dependency,started_UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
         source_hashes={p:sha(ROOT/p) for p in tracked if p.startswith(('tools/foundation_kernel003','experiments/FOUNDATION-KERNEL-003','src/genesis/foundation_gdn'))},
         environment={k:env[k] for k in config()['environment']}|{'TRITON_CACHE_DIR':env['TRITON_CACHE_DIR']},budget_s=300))
    external(output,'before_worker',remaining)
    fields='timestamp,uuid,temperature.gpu,clocks.sm,clocks.mem,memory.used,memory.free,power.draw'
    watch=dict(budget_s=300,SIGTERM=False,SIGKILL=False)
    child=None;timers=[]
    def kill(sig,key):
        if child is not None:
            try:os.killpg(child.pid,sig);watch[key]=True
            except ProcessLookupError:pass
    try:
        with (output/'stdout.log').open('w') as stdout,(output/'stderr.log').open('w') as stderr:
            child=subprocess.Popen([sys.executable,__file__,'worker','--output',str(output),'--started',str(started)],
                cwd=ROOT,env=env,stdout=stdout,stderr=stderr,start_new_session=True)
            # Absolute campaign deadlines also cover a hung sampler or process leader exit.
            for t,sig,key in ((290,signal.SIGTERM,'SIGTERM'),(298,signal.SIGKILL,'SIGKILL')):
                alarm=threading.Timer(max(0,t-(time.monotonic()-started)),kill,args=(sig,key));alarm.daemon=True;alarm.start();timers.append(alarm)
            while child.poll() is None:
                try:
                    smi=subprocess.run(['nvidia-smi','--query-gpu='+fields,'--format=csv,noheader'],capture_output=True,text=True,timeout=2)
                    append(output/'telemetry.jsonl','external','sample',fields=fields,stdout=smi.stdout,stderr=smi.stderr,returncode=smi.returncode)
                except Exception as e:append(output/'telemetry.jsonl','external','error',message=repr(e))
                try:child.wait(timeout=5)
                except subprocess.TimeoutExpired:pass
    finally:
        if child is not None:
            watch['cleanup']=kill_owned_group(child)
            child.wait(timeout=1)
            watch['exit_code']=child.returncode
        for alarm in timers:alarm.cancel()
        try:external(output,'after_worker',remaining)
        except BaseException as error:watch['external_error']=repr(error)
        watch['elapsed_s']=time.monotonic()-started
        write(output/'WATCHDOG.json',watch)
        if not (output/'SUMMARY.json').exists():
            status={k:'NOT_TESTED' for k in STATUSES}
            # Incomplete memory observation cannot certify a pass.
            status.update(MEMORY_BUDGET='FAIL',OVERALL_KERNEL_GATE='PARTIAL',error='Worker interrupted; inspect durable events')
            write(output/'SUMMARY.json',status)
        summary=json.loads((output/'SUMMARY.json').read_text())
        write(output/'SUMMARY.json',reconcile(summary,watch))
    return 0 if child is not None and child.returncode==0 else 2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['preflight','run','worker','dependencies'])
    p.add_argument('--output',type=Path)
    p.add_argument('--started',type=float)
    args=p.parse_args()
    if args.mode=='preflight':preflight();return 0
    if args.mode=='dependencies':print(json.dumps(verify_wheels(),indent=2));return 0
    if args.mode=='run':return run(args.output.resolve())
    return worker(args.output.resolve(),args.started)


if __name__=='__main__':
    raise SystemExit(main())
