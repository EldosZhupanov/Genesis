"""CPU-only preparation entrypoint. No GPU execution path is enabled in this design.

Reuses qualified single-native-thread supervisor, journal and owned cleanup.
GPU authorization cannot override GO_DESIGN_ONLY; a complete reviewed execution
runtime and bounded specialization estimate must exist first.
"""
from __future__ import annotations
import argparse
import io
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
OUT = ROOT/'results/foundation_model_gate004/preparation'


def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write('\n')


def cpu_worker(output, family, scale, fault=''):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU-only entrypoint requires CUDA_VISIBLE_DEVICES empty')
    import torch
    from torch.nn import functional as F
    from genesis.foundation import FoundationConfig, FoundationState, FoundationLM
    from genesis.foundation_gdn import scan, triangular_chunk
    from genesis.foundation_model004 import Model004, Operator004, weight_hash, storage_accounting
    from tools.foundation_eventlog_repair_proposal import append
    from tools.foundation_bf16_prepare001 import sha
    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    scope = 'CPU_REFERENCE_FULL_SCALE' if scale == 'S' else 'CPU_MOCK_NOT_GPU'
    def emit(stage, **data):
        return append(output/'events.jsonl', 'model004', stage, scope=scope, family=family, **data)
    def save(name, data):
        path = output/(name+'.pt')
        torch.save(data, path)
        emit('witness', path=path.name, sha256=sha(path))
    def close(a, b, label, atol=2e-5, rtol=2e-4):
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise AssertionError('Nonfinite '+label)
        err = float((a.double()-b.double()).abs().max())
        emit('comparison', label=label, max_abs=err, atol=atol, rtol=rtol)
        if not torch.allclose(a,b,atol=atol,rtol=rtol):
            save('failure_'+label.replace('/','_'),dict(actual=a.detach(),reference=b.detach(),atol=atol,rtol=rtol))
        torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
    status = dict(scope=scope, CPU_CORRECTNESS='NOT_TESTED', GPU_MODEL='NOT_TESTED',
                  family=family, scale=scale, first_error=None)
    try:
        emit('cpu_intake_mock', cuda_initialized=torch.cuda.is_initialized(), native_cuda='NOT_QUERIED')
        if torch.cuda.is_initialized():
            raise RuntimeError('Unexpected CUDA context')
        c = FoundationConfig.scale_s(family) if scale == 'S' else FoundationConfig(
            family=family, vocab=64, d=32, layers=4, head=8, kv_heads=1, ffn=64)
        torch.manual_seed(40004)
        model = Model004(c).eval()
        original_hash = weight_hash(model)
        reference = Model004(c, independent_attention=True).eval()
        reference.load_state_dict(model.state_dict())
        reference_hash = weight_hash(reference)
        assert original_hash == reference_hash
        tokens = ((torch.arange(2*129).reshape(2,129)*37+11) % c.vocab).long()
        ids = tokens[:1, :9] if scale == 'S' else tokens[:, :65]
        trace = []
        def mock_call(**kw):
            q,k,v,g,beta = [kw[n] for n in ('q','k','v','g','beta')]
            out,state = scan(q,k,v,g,beta,kw['initial_state'])
            out = out.to(v.dtype)
            if fault == 'dtype': out = out.double()
            if fault == 'shape': out = out[:,:-1]
            if fault == 'nan': out = out*float('nan')
            if fault == 'mismatch': out = out+1
            return out,state
        op = Operator004(mock_call, mock_call, cpu_mock=True, trace=trace)
        for block in model.blocks:
            if hasattr(block.mixer, 'operator'):
                block.mixer.operator = op
        mode = 'reference' if scale == 'S' else 'fla_chunk'
        with torch.no_grad():
            full, state = model(ids, backend=mode)
            golden, refstate = reference(ids, backend='oracle_chunk')
            close(full, golden, 'independent_attention_and_triangular')
            save('forward', dict(logits=full, reference=golden, state=state.payload(),
                                 state_storage=storage_accounting(state)))
            n = ids.shape[1]
            cuts = [0, 4, n] if scale == 'S' else [0,31,64,65]
            parts=[];s=None
            for a,b in zip(cuts,cuts[1:]):
                o,s = model(ids[:,a:b],s,backend=mode);parts.append(o)
            close(torch.cat(parts,1),full,'full_vs_chunks')
            token=[];s=None
            for t in range(n):
                o,s = model(ids[:,t:t+1],s,backend='reference' if scale=='S' else 'fla_recurrent')
                token.append(o)
            close(torch.cat(token,1),full,'full_vs_tokens')
            _,prefix = model(ids[:,:4],backend=mode)
            tail,suffix = model(ids[:,4:],prefix,backend=mode)
            close(tail,full[:,4:],'prefill_decode_position_offsets')
            restored = FoundationState.from_payload(prefix.payload(),c)
            close(model(ids[:,4:],restored,backend=mode)[0],tail,'state_restore',atol=0,rtol=0)
            changed=ids.clone();changed[:,4:]=(changed[:,4:]+3)%c.vocab
            other,_=model(changed,backend=mode)
            close(other[:,:4],full[:,:4],'causal_suffix_invariance',atol=0,rtol=0)
            lengths=torch.tensor([n-2]) if scale=='S' else torch.tensor([31,0])
            padded,ps=model(ids,lengths=lengths,backend=mode)
            one=torch.full((ids.shape[0],1),13,dtype=torch.long)
            continued,_=model(one,ps,backend=mode)
            for row,valid in enumerate(lengths.tolist()):
                assert torch.count_nonzero(padded[row,valid:])==0
                isolated=torch.cat((ids[row:row+1,:valid],one[row:row+1]),1)
                expected,_=model(isolated,backend=mode)
                close(continued[row:row+1],expected[:,-1:],'padding_resume_'+str(row))
            reset=torch.ones(ids.shape[0],dtype=torch.bool)
            reset_logits,_=model(one,state,reset=reset,backend=mode)
            close(reset_logits,model(one,backend=mode)[0],'document_reset')
            packed=model.document_forward(ids,[4],backend=mode)
            expected=torch.cat([model(ids[:,:4],backend=mode)[0],model(ids[:,4:],backend=mode)[0]],1)
            close(packed,expected,'synchronous_packed_documents',atol=0,rtol=0)
            if ids.shape[0]>1:
                close(full[:1],model(ids[:1],backend=mode)[0],'batch_isolation')
        # Standard teacher-forced next-token CE, no optimizer or weight changes.
        model.zero_grad(set_to_none=True)
        logits,_=model(ids,backend=mode)
        target=tokens[:ids.shape[0],1:ids.shape[1]+1]
        loss=F.cross_entropy(logits.float().reshape(-1,c.vocab),target.reshape(-1))
        if fault=='loss_nan':loss=loss*float('nan')
        if not torch.isfinite(loss):raise AssertionError('Nonfinite loss')
        loss.backward()
        if fault=='missing_gradient':model.head.weight.grad=None
        norms={}
        for name,p in model.named_parameters():
            if p.grad is None or not torch.isfinite(p.grad).all():raise AssertionError('Missing/nonfinite gradient '+name)
            norms[name]=float(p.grad.double().norm())
        global_norm=sum(x*x for x in norms.values())**.5
        if global_norm<=0 or norms['head.weight']<=0 or norms['embedding.weight']<=0:
            raise AssertionError('Expected connected read/write gradients')
        # CPU gradient numerical comparison against own-weight independent oracle.
        reference.zero_grad(set_to_none=True)
        gl,_=reference(ids,backend='oracle_chunk')
        gl_loss=F.cross_entropy(gl.float().reshape(-1,c.vocab),target.reshape(-1));gl_loss.backward()
        selected=['head.weight','embedding.weight','norm.weight','blocks.0.ffn.down.weight',
                  'blocks.0.mixer.q.weight','blocks.0.mixnorm.weight']
        if family=='B':selected+=['blocks.0.mixer.a.weight','blocks.0.mixer.b.weight',
                                 'blocks.0.mixer.A_log','blocks.0.mixer.dt_bias','blocks.3.mixer.k.weight']
        samples={}
        rp=dict(reference.named_parameters())
        for name in selected:
            grad=dict(model.named_parameters())[name].grad
            close(grad,rp[name].grad,'gradient/'+name,atol=2e-6,rtol=2e-3)
            indices=torch.linspace(0,grad.numel()-1,min(128,grad.numel())).long()
            samples[name]=dict(shape=list(grad.shape),indices=indices,
                               actual=grad.detach().flatten()[indices],
                               reference=rp[name].grad.detach().flatten()[indices],
                               scope='Full tensor compared in CPU memory; fixed coordinate witnesses retained')
        save('gradients',dict(loss=float(loss.detach()),global_norm=global_norm,norms=norms,selected=samples))
        emit('gradient_connectivity',parameters=len(norms),global_norm=global_norm,
             expected_nonzero=['head.weight','embedding.weight'],all_parameter_numerical='NOT_QUALIFIED')
        assert weight_hash(model)==original_hash
        status.update(CPU_CORRECTNESS='PASS',parameters=sum(p.numel() for p in model.parameters()),
                      config=c.__dict__,weight_sha256=original_hash,operator_trace=trace,
                      loss=float(loss.detach()),global_gradient_norm=global_norm,
                      mixed_precision_gpu='NOT_TESTED',cuda_initialized=torch.cuda.is_initialized())
        if torch.cuda.is_initialized() or 'fla' in sys.modules or 'triton' in sys.modules:
            raise RuntimeError('CPU phase imported GPU backend')
        emit('cpu_checks_complete')
    except BaseException as error:
        status.update(CPU_CORRECTNESS='FAIL',first_error=dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc()))
        emit('error',**status['first_error'])
    status['wall_s']=time.monotonic()-started
    write(output/'SUMMARY.json',status)
    return 0 if status['CPU_CORRECTNESS']=='PASS' else 2


def integration(output, scale='tiny', fault='', failure_arm='B'):
    """Two actual sequential fresh workers; parent remains stdlib-only."""
    from tools import foundation_fp32_backward005 as parent
    from tools.foundation_model_supervisor004 import ModelSupervisor004
    output=Path(output).resolve()
    if not output.is_relative_to(OUT) or output.exists():
        raise ValueError('New preparation output directory required')
    started=time.monotonic()
    supervisor=ModelSupervisor004(output,budget=180,work=165,cleanup=175)
    result=dict(scope='CPU_ONLY',GPU_MODEL='NOT_TESTED',status='INCOMPLETE',arms={})
    try:
        for arm in ('A','B'):
            path=output/arm
            cmd=[sys.executable,'-B',__file__,'cpu-worker','--output',str(path),'--family',arm,'--scale',scale]
            if fault and arm==failure_arm:cmd+=['--fault',fault]
            env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','PYTHONDONTWRITEBYTECODE':'1'}
            supervisor.execute_model(arm,cmd,env=env)
            data=json.loads((path/'SUMMARY.json').read_text());result['arms'][arm]=data['CPU_CORRECTNESS']
            if data['CPU_CORRECTNESS']!='PASS':raise RuntimeError('CPU worker failed')
        result['status']='PASS'
    except BaseException as error:
        supervisor.fail(error)
        result.update(status='FAIL',first_error=supervisor.first_error)
    finally:
        try:supervisor.finish(restore=False)
        finally:
            parent.settle_or_terminal(supervisor)
            result.update(owned_remaining=sorted(supervisor.owned),cleanup_errors=supervisor.cleanup_errors,wall_s=time.monotonic()-started)
            if supervisor.cleanup_errors or supervisor.owned:result['status']='FAIL'
            # Reconcile partial/failed children even when execute raised first.
            for arm in ('A','B'):
                file=output/arm/'SUMMARY.json'
                if file.exists():result['arms'][arm]=json.loads(file.read_text())['CPU_CORRECTNESS']
            write(output/'INTEGRATION_SUMMARY.json',result)
            supervisor.restore()
    return 0 if result['status']=='PASS' else 2


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['cpu-worker','cpu-integration','execute'])
    parser.add_argument('--output',type=Path)
    parser.add_argument('--family',choices=['A','B'],default='A')
    parser.add_argument('--scale',choices=['tiny','S'],default='tiny')
    parser.add_argument('--fault',default='')
    args=parser.parse_args()
    if args.phase=='execute':
        parser.error('GO_DESIGN_ONLY: GPU runtime/authorization not enabled; no claim created')
    if args.phase=='cpu-worker':return cpu_worker(args.output,args.family,args.scale,args.fault)
    return integration(args.output,args.scale,args.fault)


if __name__=='__main__':raise SystemExit(main())
