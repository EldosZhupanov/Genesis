"""Watched GPU worker. Never execute directly without foundation_gate_watch.py."""
from __future__ import annotations
import argparse
from contextlib import nullcontext
import copy
import ctypes
from dataclasses import asdict
import gc
import hashlib
import io
import json
from pathlib import Path
import signal
import statistics
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))


class GateFailure(RuntimeError):pass


def write_json(path,value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n');temporary.replace(path)


def main(args):
    # Parent starts the deadline before process launch; no CUDA import before now.
    import torch
    from torch.nn import functional as F
    from genesis.foundation import FoundationConfig,FoundationLM,FoundationState
    from genesis.foundation_gdn import scan,execute
    import importlib.metadata
    stopped=[False]
    signal.signal(signal.SIGTERM,lambda *_:stopped.__setitem__(0,True))
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    journal=args.output/'journal.jsonl'
    config=json.loads((ROOT/'experiments/FOUNDATION-ENGINEERING-001/CONFIG.json').read_text())
    perf=config['performance']
    summary={'status':'INCOMPLETE','engineering':'NO-GO','backend':'NOT_EXECUTED',
             'errors':[],'measurements':0,'start_monotonic':args.started}
    rows=[];checks=[]

    def event(kind,**payload):
        value={'kind':kind,'elapsed_s':time.monotonic()-args.started,**payload}
        with journal.open('a') as f:f.write(json.dumps(value,sort_keys=True)+'\n');f.flush()
        print(json.dumps({'kind':kind,'elapsed_s':round(value['elapsed_s'],3),
                          **{k:v for k,v in payload.items() if k in ('name','family','T','batch','status')}}),flush=True)
        return value

    def guard():
        if stopped[0] or time.monotonic()>=args.started+min(570,args.budget_s-30):
            raise TimeoutError('Cooperative570s cutoff;no extra GPU campaign')
        if torch.cuda.is_initialized() and torch.cuda.memory_allocated()>4608*2**20:
            raise GateFailure('Allocated memory exceeds fixed4608MiB limit')

    def compare(name,actual,reference,relative,absolute):
        a=actual.detach().float().cpu();b=reference.detach().float().cpu()
        finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all())
        error=a-b;maximum=float(error.abs().max());rms=float(b.square().mean().sqrt())
        normalized=float(error.square().mean().sqrt())/max(rms,1e-6)
        passed=finite and maximum<=absolute and (normalized<=relative if rms>=1e-6 else maximum<=1e-5)
        checks.append(event('comparison',name=name,max_abs=maximum,nrmse=normalized,
                            reference_rms=rms,relative_limit=relative,absolute_limit=absolute,
                            finite=finite,status='PASS' if passed else 'FAIL'))
        if not passed:raise GateFailure('Numerical gate failed: '+name)

    def finite(name,tensor):
        if not bool(torch.isfinite(tensor).all()):raise GateFailure('Nonfinite '+name)

    def measure(fn,warmup=None,repeats=None):
        warmup=perf['warmup'] if warmup is None else warmup
        repeats=perf['repeats'] if repeats is None else repeats
        for _ in range(warmup):guard();result=fn();torch.cuda.synchronize()
        timings=[];events=[]
        for _ in range(repeats):
            guard();torch.cuda.synchronize()
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            before=time.perf_counter();start.record();result=fn();end.record();torch.cuda.synchronize()
            timings.append((time.perf_counter()-before)*1000);events.append(start.elapsed_time(end))
        finite('measurement output',result[0] if isinstance(result,tuple) else result)
        return {'wall_ms':timings,'cuda_event_ms':events,'median_wall_ms':statistics.median(timings),
                'min_wall_ms':min(timings),'max_wall_ms':max(timings),'ratio':max(timings)/min(timings)}

    try:
        event('stage',name='CUDA and vetted FLA import')
        guard()
        if not torch.cuda.is_available():raise GateFailure('CUDA unavailable')
        device=torch.device('cuda:0');free,total=torch.cuda.mem_get_info()
        if free<5120*2**20:raise GateFailure('Less than5120MiB freeVRAM at intake')
        torch.cuda.set_per_process_memory_fraction((4608*2**20)/total,device)
        env={'python':sys.version,'torch':torch.__version__,'CUDA_build':torch.version.cuda,
             'GPU':torch.cuda.get_device_name(),'capability':list(torch.cuda.get_device_capability()),
             'VRAM_total_bytes':total,'VRAM_free_bytes':free,
             'BF16_supported':torch.cuda.is_bf16_supported(),
             'torch_arch_list':torch.cuda.get_arch_list(),
             'triton_version':importlib.metadata.version('triton'),
             'SDPA_flash_enabled':torch.backends.cuda.flash_sdp_enabled(),
             'SDPA_math_enabled':torch.backends.cuda.math_sdp_enabled()}
        driver=ctypes.CDLL('libcuda.so.1');version=ctypes.c_int()
        env['cuDriverGetVersion_status']=driver.cuDriverGetVersion(ctypes.byref(version));env['CUDA_driver_api']=version.value
        runtime_paths={line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if 'libcudart.so' in line}
        if runtime_paths:
            runtime=ctypes.CDLL(sorted(runtime_paths)[0]);runtime_version=ctypes.c_int()
            env['cudaRuntimeGetVersion_status']=runtime.cudaRuntimeGetVersion(ctypes.byref(runtime_version))
            env['CUDA_runtime_api']=runtime_version.value
        else:env['CUDA_runtime_api']='not recovered;build version recorded separately'
        env['allocator_cap_bytes']=4608*2**20
        write_json(args.output/'environment_before_fla.json',env)
        from tools.prepare_foundation_deps import prepare
        prepare(args.deps,ROOT/'experiments/FOUNDATION-ENGINEERING-001/DEPENDENCIES_INTAKE.json')
        sys.path[:0]=[str(args.deps/'fla-core'),str(args.deps/'einops')]
        import fla,triton,einops
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        env.update(fla_version=fla.__version__,fla_path=fla.__file__,triton_path=triton.__file__,
                   einops_version=einops.__version__,einops_path=einops.__file__)
        write_json(args.output/'environment.json',env)
        if env['capability']!=[8,9]:raise GateFailure('Protocol targets observedSM89;hardware changed')
        summary['backend']='FLA_TRITON_0.6.0';torch.manual_seed(12001)
        # Capability tests do not attempt backends already known to be unsupported.
        from torch.nn.attention import SDPBackend,sdpa_kernel
        for dtype in (torch.float16,torch.bfloat16,torch.float32):
            q=torch.randn(1,8,16,64,device=device,dtype=dtype)
            k=torch.randn(1,2,16,64,device=device,dtype=dtype);v=torch.randn_like(k)
            params=torch.backends.cuda.SDPAParams(q,k,v,None,0.,True,True)
            supported=torch.backends.cuda.can_use_flash_attention(params)
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION if supported else SDPBackend.MATH):
                output=F.scaled_dot_product_attention(q,k,v,is_causal=True,enable_gqa=True)
            finite('SDPA'+str(dtype),output)
            event('SDPA',name=str(dtype),flash_supported=supported,used='FLASH' if supported else 'MATH')
        del q,k,v,output

        # Independent FP32 oracle, quantized BF16 inputs; nonzero rectangular h0.
        for index,(T,K,V,H,B) in enumerate([(33,32,64,2,2),(129,64,64,8,1),(4096,64,64,8,1)]):
            guard();event('stage',name=f'GDN primitive{index} T{T}')
            generator=torch.Generator().manual_seed(12001+index)
            q,k=[F.normalize(torch.randn(B,T,H,K,generator=generator),dim=-1).bfloat16() for _ in range(2)]
            v=torch.randn(B,T,H,V,generator=generator).bfloat16()
            g=-torch.rand(B,T,H,generator=generator)*.03
            beta=.05+1.9*torch.rand(B,T,H,generator=generator)
            h0=torch.randn(B,H,K,V,generator=generator)*.1
            cpu=(q,k,v,g,beta,h0);reference,state_ref=scan(*cpu)
            cuda=tuple(x.to(device) for x in cpu)
            with torch.no_grad():
                chunk,state=execute(*cuda[:5],cuda[5],mode='fla_chunk')
                recurrent,state_r=execute(*cuda[:5],cuda[5],mode='fla_recurrent')
            if index==0:
                torch.save({'inputs':cpu,'reference':reference,'reference_state':state_ref,
                            'chunk':chunk.cpu(),'chunk_state':state.cpu(),'recurrent':recurrent.cpu(),
                            'recurrent_state':state_r.cpu()},args.output/'primitive_witness.pt')
            for name,o,s in [('chunk',chunk,state),('recurrent',recurrent,state_r)]:
                compare(f'primitive{index}/{name}/output',o,reference,.025,.1)
                compare(f'primitive{index}/{name}/state',s,state_ref,.025,.1)
            del cpu,cuda,chunk,state,recurrent,state_r,reference,state_ref,q,k,v,g,beta,h0
        guard();event('stage',name='GDN chunk backward versus independent scan')
        torch.manual_seed(12004)
        q,k=[F.normalize(torch.randn(1,17,2,32),dim=-1).bfloat16() for _ in range(2)]
        v=torch.randn(1,17,2,64).bfloat16();g=-torch.rand(1,17,2)*.03
        beta=.05+1.9*torch.rand(1,17,2);h0=torch.randn(1,2,32,64)*.1
        cpu=tuple(x.float().requires_grad_() for x in (q,k,v,g,beta,h0))
        gpu=tuple(x.to(device).detach().requires_grad_() for x in (q,k,v,g,beta,h0))
        o,s=scan(*cpu);ref_grads=torch.autograd.grad(o.square().mean()+s.square().mean(),cpu)
        o,s=execute(*gpu[:5],gpu[5],mode='fla_chunk')
        grads=torch.autograd.grad(o.float().square().mean()+s.square().mean(),gpu)
        torch.save({'inputs':tuple(x.detach() for x in cpu),
                    'reference_gradients':tuple(x.detach() for x in ref_grads),
                    'GPU_gradients':tuple(x.detach().cpu() for x in grads)},args.output/'gradient_witness.pt')
        for name,a,b in zip(['q','k','v','log_alpha','beta','initial_state'],grads,ref_grads):
            compare('gradient/'+name,a,b,.05,.15)
        del cpu,gpu,o,s,grads,ref_grads,q,k,v,g,beta,h0

        def model_checks(model,ids,prefix):
            with torch.no_grad():
                full,state=model(ids,backend='fla_chunk')
                repeated,_=model(ids,backend='fla_chunk')
                compare(prefix+'/repeat',repeated,full,0,0)
                parts=[];s=None
                for t in range(ids.shape[1]):
                    y,s=model(ids[:,t:t+1],s,backend='fla_recurrent');parts.append(y)
                compare(prefix+'/token',torch.cat(parts,1),full,.04,.15)
                parts=[];u=None
                for a,b in [(0,7),(7,19),(19,ids.shape[1])]:
                    y,u=model(ids[:,a:b],u,backend='fla_chunk');parts.append(y)
                compare(prefix+'/chunks',torch.cat(parts,1),full,.04,.15)
                for i,(s1,s2) in enumerate(zip(state.layers,s.layers)):
                    if 'matrix' in s1:compare(prefix+f'/tokenstate{i}',s2['matrix'],s1['matrix'],.04,.15)
                    for key in ('k','v','conv'):
                        if key in s1:compare(prefix+f'/token{i}/{key}',s2[key],s1[key],.04,.15)
                for i,(s1,s2) in enumerate(zip(state.layers,u.layers)):
                    for key in ('matrix','k','v','conv'):
                        if key in s1:compare(prefix+f'/chunk{i}/{key}',s2[key],s1[key],.04,.15)
                changed=ids.clone();changed[:,13:]=(changed[:,13:]+1)%model.config.vocab
                other,_=model(changed,backend='fla_chunk')
                compare(prefix+'/causal-prefix',other[:,:13],full[:,:13],0,0)
                blob=io.BytesIO();torch.save(state.payload(),blob);blob.seek(0)
                restored=FoundationState.from_payload(torch.load(blob,weights_only=True),model.config,device)
                step=ids[:,:1]
                compare(prefix+'/restore',model(step,restored,backend='fla_recurrent')[0],
                        model(step,state,backend='fla_recurrent')[0],0,0)
                lengths=torch.tensor([17,23],device=device)[:ids.shape[0]]
                padded,ps=model(ids,lengths=lengths,backend='fla_chunk')
                continuation=model(step,ps,backend='fla_recurrent')[0]
                for i,n in enumerate(lengths.tolist()):
                    expected,_=model(torch.cat((ids[i:i+1,:n],step[i:i+1]),1),backend='fla_chunk')
                    compare(prefix+f'/padding{i}',padded[i:i+1,:n],
                            model(ids[i:i+1,:n],backend='fla_chunk')[0],.04,.15)
                    compare(prefix+f'/pad-resume{i}',continuation[i:i+1],expected[:,-1:],.04,.15)
                reset=model(ids[:,19:],state,reset=torch.ones(ids.shape[0],device=device,dtype=torch.bool),backend='fla_chunk')[0]
                compare(prefix+'/reset',reset,model(ids[:,19:],backend='fla_chunk')[0],.04,.15)
                packed=model.document_forward(ids,[13],backend='fla_chunk')
                expected=torch.cat((model(ids[:,:13],backend='fla_chunk')[0],model(ids[:,13:],backend='fla_chunk')[0]),1)
                compare(prefix+'/packed-documents',packed,expected,0,0)
                return full,state.bytes_by_kind()

        for family in ('A','B'):
            guard();event('stage',name='Tiny complete model correctness',family=family)
            torch.cuda.empty_cache()
            if torch.cuda.mem_get_info()[0]<5120*2**20:raise GateFailure('FreeVRAM below5120MiB before model creation')
            c=FoundationConfig(family=family,vocab=256,d=128,layers=4,head=64,kv_heads=1,ffn=384 if family=='A' else 288)
            torch.manual_seed(12002);m=FoundationLM(c).to(device=device,dtype=torch.bfloat16).eval()
            ids=torch.randint(0,c.vocab,(2,25),device=device)
            reference_model=copy.deepcopy(m).cpu().float()
            with torch.no_grad():reference=reference_model(ids.cpu(),backend='reference')[0]
            full,_=model_checks(m,ids,'tiny'+family)
            compare('tiny'+family+'/BF16-FP32',full,reference,.05,.2)
            del m,reference_model,reference,full,ids
        gc.collect();torch.cuda.empty_cache()

        models={}
        for family in ('A','B'):
            torch.manual_seed(12002);c=FoundationConfig(**config['models'][family])
            m=FoundationLM(c).bfloat16().eval();models[family]=m
            n=sum(p.numel() for p in m.parameters())
            if n!=({'A':69744640,'B':68693584}[family]):raise GateFailure('ScaleSparameter count mismatch')
            weight_hash=hashlib.sha256()
            for name,p in m.named_parameters():
                weight_hash.update(name.encode());weight_hash.update(p.detach().contiguous().view(torch.uint8).numpy().tobytes())
            event('model',family=family,parameters=n,config=asdict(c),initial_weight_sha256=weight_hash.hexdigest(),
                  weight_bytes=sum(p.numel()*p.element_size() for p in m.parameters()))
            guard();event('stage',name='ScaleS streaming correctness',family=family)
            reference_model=copy.deepcopy(m).float()
            m.to(device);ids=torch.randint(0,c.vocab,(1,25),device=device)
            full,sizes=model_checks(m,ids,'S'+family)
            with torch.no_grad():reference=reference_model(ids.cpu(),backend='reference')[0]
            compare('S'+family+'/BF16-FP32',full,reference,.05,.2)
            event('state_sizes',family=family,bytes=sizes)
            m.cpu();del ids,full,reference_model,reference;gc.collect();torch.cuda.empty_cache()

        for cell,T in enumerate(perf['lengths']):
            for batch in perf['batches']:
                for family in (('A','B') if (cell+batch)%2 else ('B','A')):
                    guard();event('stage',name='Performance',family=family,T=T,batch=batch)
                    m=models[family].to(device);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                    generator=torch.Generator(device=device).manual_seed(12003+T+batch)
                    ids=torch.randint(0,m.config.vocab,(batch,T),device=device,generator=generator)
                    steps=perf['decode_steps']
                    tokens=torch.randint(0,m.config.vocab,(batch,steps),device=device,generator=generator)
                    with torch.inference_mode():
                        prefill=measure(lambda:m(ids,backend='fla_chunk'))
                        _,initial=m(ids,backend='fla_chunk')
                        def decode():
                            state=initial;y=None
                            for t in range(steps):y,state=m(tokens[:,t:t+1],state,backend='fla_recurrent',last_only=True)
                            return y,state
                        decoding=measure(decode)
                        last,state=decode();finite('decode',last)
                    allocated=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
                    row=event('measurement',family=family,T=T,batch=batch,prefill=prefill,decode8=decoding,
                              prefill_tokens_per_s=batch*T/(prefill['median_wall_ms']/1000),
                              decode_tokens_per_s=batch*steps/(decoding['median_wall_ms']/1000),
                              decode_ms_per_token=decoding['median_wall_ms']/steps,
                              peak_allocated_bytes=allocated,peak_reserved_bytes=reserved,
                              prefill_state_bytes=initial.bytes_by_kind(),decode_state_bytes=state.bytes_by_kind())
                    rows.append(row);summary['measurements']=len(rows)
                    if allocated>4608*2**20:raise GateFailure('Peak allocated memory limit exceeded')
                    if prefill['ratio']>2 or decoding['ratio']>2:raise GateFailure('Warmed timing max/min exceeds fixed2x stability limit')
                    m.cpu();del initial,state,last,ids,tokens,decode;gc.collect();torch.cuda.empty_cache()

        # One actual AdamW update per model, only after inference measurements.
        del models,m;gc.collect();torch.cuda.empty_cache()
        for family in ('A','B'):
            guard();event('stage',name='Forward/backward and single optimizer diagnostic',family=family)
            torch.manual_seed(12002);m=FoundationLM(FoundationConfig.scale_s(family)).to(device)
            opt=torch.optim.AdamW(m.parameters(),lr=1e-4,foreach=False)
            generator=torch.Generator(device=device).manual_seed(12005)
            ids=torch.randint(0,m.config.vocab,(1,128),device=device,generator=generator)
            def fb():
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):logits,_=m(ids,backend='fla_chunk')
                loss=logits.float().square().mean();loss.backward();return loss
            torch.cuda.reset_peak_memory_stats();fb_timing=measure(fb)
            if not all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in m.parameters()):
                raise GateFailure('Missing/nonfinite model gradient')
            torch.cuda.synchronize();before=time.perf_counter();opt.step();torch.cuda.synchronize()
            elapsed=(time.perf_counter()-before)*1000
            event('optimizer_diagnostic',family=family,T=128,batch=1,forward_backward=fb_timing,
                  optimizer_first_step_ms=elapsed,optimizer_updates=1,precision='FP32 parameters/BF16 autocast/FP32 gradients+AdamW moments',
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
            guard();del m,opt,ids,fb;gc.collect();torch.cuda.empty_cache()
        guard();summary.update(status='COMPLETED',engineering='GO',backend='OPTIMIZED_PASS')
    except BaseException as e:
        summary['errors'].append({'type':type(e).__name__,'message':str(e),'traceback':traceback.format_exc()})
        summary['status']='INCOMPLETE' if isinstance(e,TimeoutError) else 'FAILED'
        if summary['backend']=='NOT_EXECUTED':summary['backend']='REFERENCE_ONLY'
        event('error',name=str(e),error_type=type(e).__name__)
    finally:
        summary['elapsed_s']=time.monotonic()-args.started
        summary['checks']=len(checks);write_json(args.output/'SUMMARY.json',summary)
        write_json(args.output/'measurements.json',rows);write_json(args.output/'checks.json',checks)
        event('final',status=summary['status'])
    return 0 if summary['engineering']=='GO' else 2


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--deps',type=Path,required=True);p.add_argument('--started',type=float,required=True)
    p.add_argument('--budget-s',type=float,default=600)
    raise SystemExit(main(p.parse_args()))
