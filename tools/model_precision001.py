"""CPU-only fixed-weight precision experiments. No upstream imports/GPU kernels.

Policies are diagnostic arithmetic islands, not changes to model architecture.
Historical foundation.py/model004.py are immutable. Full references share frozen
projections/norms; independent attention/triangular core are explicitly identified.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import types
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
DESIGN=ROOT/'research/experiments/FOUNDATION-MODEL-PRECISION-001'
OUT=ROOT/'results/foundation_model_precision_audit_001'


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
    with Path(p).open('x') as f:json.dump(d,f,indent=2,sort_keys=True);f.write('\n')


def imports():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CPU only, empty CUDA_VISIBLE_DEVICES required')
    import torch
    torch.set_num_threads(2)
    if torch.cuda.is_initialized():raise RuntimeError('Unexpected CUDA initialization')
    return torch


def metrics(a,b):
    torch=imports();actual_dtype=str(a.dtype);reference_dtype=str(b.dtype);a=a.detach().double();b=b.detach().double();delta=a-b
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Nonfinite comparison')
    den=float(b.norm());num=float(delta.norm());an=float(a.norm())
    return dict(max_abs=float(delta.abs().max()),rms=float(delta.square().mean().sqrt()),
                numerator_l2=num,reference_l2=den,actual_l2=an,relative_l2=num/max(den,1e-30),
                cosine=float((a.flatten()@b.flatten())/max(an*den,1e-30)),
                normalized_elementwise_max=float((delta.abs()/(.002+.20*b.abs())).max()),
                historical_FP32_violations=int((delta.abs()>2e-5+2e-4*b.abs()).sum()),
                actual_dtype=actual_dtype,reference_dtype=reference_dtype,scope='Metrics computed in FP64; reference is denominator')


def value_hash(model):
    digest=hashlib.sha256()
    for n,p in model.named_parameters():
        a=p.detach().float().cpu().contiguous()
        digest.update((n+str(tuple(a.shape))).encode());digest.update(a.numpy().tobytes())
    return digest.hexdigest()


class Recorder:
    def __init__(self):self.data={}
    def __call__(self,name,x):
        self.data.setdefault(name,[]).append(x.detach().cpu().clone())
        return x
    def joined(self):
        import torch
        return {n:torch.cat(xs,dim=1) for n,xs in self.data.items()}


def make_model(family, islands=(), *, quantized=True, recorder=None, core_reference='scan',true_double=False,config=None):
    torch=imports()
    from torch.nn import functional as F
    from genesis.foundation import FoundationConfig,GDN
    from genesis.foundation_model004 import Model004
    from genesis.foundation_gdn import scan,triangular_chunk
    torch.manual_seed(40004)
    model=Model004(config or FoundationConfig.scale_s(family)).eval()
    if quantized:model.bfloat16()
    before=value_hash(model)
    rec=recorder or (lambda name,x:x)
    islands=set(islands)

    def gdn_forward(self,x,rope=None,valid=None,cache=None,reset=None,backend='reference'):
        b,t,d=x.shape;c=self.c;h=d//c.head;name=self.precision_name
        history=x.new_zeros(b,3*d,c.conv-1) if cache is None else cache['conv']
        matrix=None if cache is None else cache['matrix']
        if reset is not None:
            history=history*~reset[:,None,None]
            if matrix is not None:matrix=matrix*~reset[:,None,None,None]
        projections=[rec(name+'/'+n,self.__getattr__(n)(x)) for n in ('q','k','v')]
        raw=torch.cat(projections,-1).transpose(1,2)
        if valid is not None:raw=raw*valid[:,None,:]
        if 'conv' in islands:raw=raw.float();history=history.float()
        combined=torch.cat((history,raw),-1)
        rec(name+'/conv_windows',combined.unfold(-1,c.conv,1).permute(0,2,1,3))
        conv=F.conv1d(combined,self.conv_weight.float() if 'conv' in islands else self.conv_weight,groups=3*d)
        rec(name+'/conv',conv.transpose(1,2))
        mixed=F.silu(conv).transpose(1,2);rec(name+'/silu',mixed)
        if 'conv' in islands:mixed=mixed.to(x.dtype)
        q,k,v=[a.view(b,t,h,c.head) for a in mixed.chunk(3,-1)]
        normalized=[F.normalize(a if a.dtype==torch.float64 else a.float(),dim=-1,eps=c.key_eps) for a in (q,k)]
        q,k=[a if 'qk_core' in islands else a.to(x.dtype) for a in normalized]
        if 'qk_core' in islands:v=v.float()
        rec(name+'/q_normalized',q);rec(name+'/k_normalized',k)
        a=F.linear(x.float(),self.a.weight.float()) if 'a' in islands else self.a(x)
        bp=F.linear(x.float(),self.b.weight.float()) if 'b' in islands else self.b(x)
        rec(name+'/a_projection',a);rec(name+'/b_projection',bp)
        ga=a if true_double else a.float();gb=bp if true_double else bp.float()
        al=self.A_log if true_double else self.A_log.float();dt=self.dt_bias if true_double else self.dt_bias.float()
        g=-al.exp()*F.softplus(ga+dt);beta=2*torch.sigmoid(gb)
        if valid is not None:g=g*valid[...,None];beta=beta*valid[...,None]
        rec(name+'/log_alpha',g);rec(name+'/alpha',g.exp());rec(name+'/beta',beta)
        if recorder is not None and core_reference=='scan':
            dtype=torch.float64 if q.dtype==torch.float64 else torch.float32
            qs,ks,vs,gs,bs=[z.to(dtype) for z in (q,k,v,g,beta)]
            state=qs.new_zeros(b,h,c.head,c.head) if matrix is None else matrix.to(dtype)
            outputs=[];states=[]
            for step in range(t):
                state=state*gs[:,step].exp()[...,None,None]
                pred=torch.einsum('bhk,bhkv->bhv',ks[:,step],state)
                correction=bs[:,step,:,None]*(vs[:,step]-pred)
                state=state+ks[:,step,...,None]*correction[:,:,None,:]
                outputs.append(torch.einsum('bhk,bhkv->bhv',qs[:,step],state));states.append(state)
            out=torch.stack(outputs,1);rec(name+'/matrix',torch.stack(states,1));final=state
        else:
            out,final=(scan if core_reference=='scan' else triangular_chunk)(q,k,v,g,beta,matrix)
        out=out.to(v.dtype);rec(name+'/readout',out)
        gate=self.gate(x).view(b,t,h,c.head);rec(name+'/output_gate_projection',gate)
        if 'out_gate' in islands:
            norm=out.float()*torch.rsqrt(out.float().square().mean(-1,keepdim=True)+c.norm_eps)
            norm=norm*self.outnorm.weight.float();product=norm*F.silu(gate.float())
        else:
            norm=self.outnorm(out.to(x.dtype));product=norm*F.silu(gate)
        rec(name+'/output_norm',norm);rec(name+'/gated_product',product)
        y=self.out(product.to(x.dtype).reshape(b,t,d));rec(name+'/out_projection',y)
        if valid is not None:
            y=y*valid[...,None];n=valid.sum(1)
            indices=n[:,None,None]+torch.arange(c.conv-1)[None,None,:]
            history=combined.gather(-1,indices.expand(b,3*d,c.conv-1))
        else:history=combined[:,:,-(c.conv-1):].clone()
        return y,dict(matrix=final,conv=history)

    for i,block in enumerate(model.blocks):
        name='blocks.'+str(i)
        if isinstance(block.mixer,GDN):
            block.mixer.precision_name=name+'.mixer'
            block.mixer.forward=types.MethodType(gdn_forward,block.mixer)
        def block_forward(self,x,index=i,**kwargs):
            name='blocks.'+str(index);res=x.float() if 'residual' in islands else x
            rec(name+'/residual_input',res)
            z=self.mixnorm(res).to(self.ffn.up.weight.dtype)
            rec(name+'/mixnorm',z);y,state=self.mixer(z,**kwargs)
            rec(name+'/mixer_output',y);res=res+y
            rec(name+'/residual_after_mix',res)
            ffn_in=self.ffnorm(res).to(self.ffn.up.weight.dtype);rec(name+'/ffnorm',ffn_in)
            ffn=self.ffn(ffn_in);rec(name+'/ffn',ffn);res=res+ffn
            if kwargs['valid'] is not None:res=res*kwargs['valid'][...,None]
            return rec(name+'/residual_output',res),state
        block.forward=types.MethodType(block_forward,block)
        if recorder is not None:
            def ffn_forward(self,x,index=i):
                n='blocks.'+str(index)+'.ffn'
                up=self.up(x);gate=self.gate(x);act=rec(n+'/silu',F.silu(gate))
                return self.down(rec(n+'/product',up*act))
            block.ffn.forward=types.MethodType(ffn_forward,block.ffn)
            if not isinstance(block.mixer,GDN):
                def gqa_forward(self,x,rope,valid=None,cache=None,reset=None,index=i,**_):
                    from genesis.foundation import _rotate
                    b,t,d=x.shape;c=self.c;h=d//c.head;n='blocks.'+str(index)+'.gqa'
                    q=self.qnorm(self.q(x).view(b,t,h,c.head)).transpose(1,2)
                    k=self.knorm(self.k(x).view(b,t,c.kv_heads,c.head)).transpose(1,2)
                    v=self.v(x).view(b,t,c.kv_heads,c.head).transpose(1,2)
                    q=_rotate(q,*rope);k=_rotate(k,*rope)
                    rec(n+'/q_rope',q.transpose(1,2));rec(n+'/k_rope',k.transpose(1,2))
                    old=0;key_valid=valid
                    if cache is not None:
                        old=cache['k'].shape[2];ov=cache['valid']
                        if reset is not None:
                            if ov is None:ov=torch.ones(b,old,dtype=torch.bool)
                            ov=ov & ~reset[:,None]
                        k=torch.cat((cache['k'],k),2);v=torch.cat((cache['v'],v),2)
                        if ov is not None or valid is not None:
                            if ov is None:ov=torch.ones(b,old,dtype=torch.bool)
                            nv=valid if valid is not None else torch.ones(b,t,dtype=torch.bool)
                            key_valid=torch.cat((ov,nv),1)
                    causal=old==0;mask=None
                    if key_valid is not None or old>0 and t>1:
                        mask=torch.arange(old+t)[None,:]<=old+torch.arange(t)[:,None]
                        mask=mask[None,None]
                        if key_valid is not None:mask=mask & key_valid[:,None,None,:]
                        if valid is not None:mask=mask & valid[:,None,:,None]
                        causal=False
                    y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=causal,dropout_p=0.,enable_gqa=True)
                    rec(n+'/attention',y.transpose(1,2))
                    y=self.out(y.transpose(1,2).reshape(b,t,d))
                    if valid is not None:y=y*valid[...,None]
                    return y,dict(k=k,v=v,valid=key_valid)
                block.mixer.forward=types.MethodType(gqa_forward,block.mixer)
    if 'residual' in islands:
        model.norm.register_forward_hook(lambda module,args,result:result.to(model.head.weight.dtype))
    if recorder is not None:
        for name,module in model.named_modules():
            if name in ('embedding','norm','head') or '.ffn.' in name or ('.mixer.' in name and not isinstance(model.blocks[int(name.split('.')[1])].mixer,GDN)):
                if isinstance(module,(torch.nn.Linear,torch.nn.Embedding)) or name in ('norm',) or name.endswith(('qnorm','knorm')):
                    module.register_forward_hook(lambda module,args,result,n=name:rec(n,result))
    if true_double:
        model.double();model.inv_freq=model.inv_freq.double()
        for b in model.blocks:
            if isinstance(b.mixer,GDN):
                b.mixer.A_log.data=b.mixer.A_log.data.double();b.mixer.dt_bias.data=b.mixer.dt_bias.data.double()
    assert value_hash(model)==before
    return model


def fixture(name):
    config=read(DESIGN/'CONFIG.json');path=DESIGN/(name+'.json')
    assert sha(path)==config['fixtures'][name]
    torch=imports();return torch.tensor([read(path)['tokens']],dtype=torch.long)


def evaluate(family,policy,islands,fixture_name,output):
    torch=imports();from torch.nn import functional as F
    from genesis.foundation import FoundationConfig
    from genesis.foundation_model004 import Model004,weight_hash
    started=time.monotonic();c=read(DESIGN/'CONFIG.json')
    if fixture_name!='exploratory':
        selection=read(OUT/'SELECTION.json')
        if selection['policy']!=policy or selection['islands']!=list(islands):raise ValueError('Confirmation candidate changed')
        assert selection['config_sha256']==sha(DESIGN/'CONFIG.json')
    tokens=fixture(fixture_name);ids=tokens[:,:-1];target=tokens[:,1:]
    actual=make_model(family,islands);frozen_hash=weight_hash(actual);values=value_hash(actual)
    assert frozen_hash==c['fixed_weight_sha_BF16'][family]
    reference=Model004(FoundationConfig.scale_s(family),independent_attention=True).eval()
    reference.load_state_dict(actual.state_dict());assert value_hash(reference)==values
    layers=[];expected=[]
    for block in actual.blocks:block.register_forward_hook(lambda mod,args,out:layers.append(out[0].detach().clone()))
    for block in reference.blocks:block.register_forward_hook(lambda mod,args,out:expected.append(out[0].detach().clone()))
    a,state=actual(ids);b,refstate=reference(ids,backend='oracle_chunk')
    loss=F.cross_entropy(a.float().flatten(0,1),target.flatten());ref_loss=F.cross_entropy(b.float().flatten(0,1),target.flatten())
    loss.backward();ref_loss.backward()
    params=dict(actual.named_parameters());refs=dict(reference.named_parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params.values())
    selected=['embedding.weight','head.weight','norm.weight','blocks.0.ffn.down.weight','blocks.0.mixer.q.weight']
    if family=='B':selected+=['blocks.0.mixer.a.weight','blocks.0.mixer.b.weight','blocks.0.mixer.A_log','blocks.0.mixer.dt_bias','blocks.3.mixer.k.weight']
    gradient={};witness={}
    for name in selected:
        x,y=params[name].grad,refs[name].grad;row=metrics(x,y)
        rounded=y.to(x.dtype)
        row.update(storage_rounding=metrics(rounded,y),residual_vs_rounded=metrics(x,rounded),actual_storage_dtype=str(x.dtype),reference_dtype=str(y.dtype))
        gradient[name]=row
        if name=='blocks.0.mixer.b.weight':witness[name]=dict(actual=x.detach(),reference=y.detach())
    score=max(metrics(a,b)['relative_l2']/.05,max(r['relative_l2'] for r in gradient.values())/.15,abs(float(loss.detach()-ref_loss.detach()))/.02)
    record=dict(family=family,policy=policy,islands=list(islands),fixture=fixture_name,scope='CPU_ONLY_EXPLORATORY' if fixture_name=='exploratory' else 'CPU_ONLY_CONFIRMATION',
        weights_sha256=frozen_hash,value_sha256=values,fixture_sha256=sha(DESIGN/(fixture_name+'.json')),logits=metrics(a,b),
        causal_ce=float(loss.detach()),reference_ce=float(ref_loss.detach()),ce_deviation=float(loss.detach()-ref_loss.detach()),gradients=gradient,
        score=score,research_targets_met=score<=1.,layerwise=[dict(layer=i,**metrics(x,y),dtype=str(x.dtype)) for i,(x,y) in enumerate(zip(layers,expected))],
        state_dtype=[str(s['matrix'].dtype) for s in state.layers if 'matrix' in s],conv_dtype=[str(s['conv'].dtype) for s in state.layers if 'conv' in s],
        parameters=sum(p.numel() for p in actual.parameters()),parameter_bytes=sum(p.numel()*p.element_size() for p in actual.parameters()),
        gradient_bytes=sum(p.grad.numel()*p.grad.element_size() for p in actual.parameters()),
        all_connected_finite=True,weight_values_unchanged=(value_hash(actual)==values),wall_s=time.monotonic()-started,
        precision_contract='coreFP32 with qk_core otherwise modeldtype; gatesFP32; sensitive parametersFP32',GPU='NOT_TESTED')
    assert record['weight_values_unchanged'] and record['parameters']==c['models'][family]
    torch.save(dict(logits=a.detach(),reference=b.detach(),b_gradient=witness,scope='CPU only'),output.with_suffix('.pt'))
    record['witness_sha256']=sha(output.with_suffix('.pt'));write(output,record)
    assert not torch.cuda.is_initialized()
    return record


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--family',choices=['A','B'],default='B');parser.add_argument('--policy',required=True)
    parser.add_argument('--fixture',default='exploratory');parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();config=read(DESIGN/'CONFIG.json')
    islands=read(OUT/'P8_PLAN.json')['islands'] if args.policy=='P8' else config['policies'][args.policy]
    evaluate(args.family,args.policy,islands,args.fixture,args.output)


if __name__=='__main__':main()
