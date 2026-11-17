"""Canonical minimal foundation A/B. Does not replace frozen EXP models.

Randomly initialized engineering models; no language-model quality claim. State
is functional (KV concatenation), explicit and serializable. Padding is right-
padding per call. Document resets may occur at call boundaries or shared splits.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass
from contextlib import nullcontext
import hashlib
import json

import torch
from torch import nn
from torch.nn import functional as F

from .foundation_gdn import execute


@dataclass(frozen=True)
class FoundationConfig:
    family: str = 'A'
    vocab: int = 32768
    d: int = 512
    layers: int = 12
    head: int = 64
    kv_heads: int = 2
    ffn: int = 1536
    conv: int = 4
    norm_eps: float = 1e-6
    key_eps: float = 1e-6
    rope_theta: float = 10000.0

    def __post_init__(self):
        if self.family not in ('A','B') or self.layers%4 or self.d%self.head:
            raise ValueError('Expected A/B, layers divisible4, integral head count')
        if (self.d//self.head)%self.kv_heads or self.head%2:
            raise ValueError('Invalid GQA grouping or rotary dimension')

    @classmethod
    def scale_s(cls,family):
        return cls(family=family,ffn=1536 if family=='A' else 1152)

    def fingerprint(self):
        return hashlib.sha256(json.dumps(asdict(self),sort_keys=True).encode()).hexdigest()


class ByteTokenizer:
    """Shared reversible engineering codec; not a trained foundation tokenizer."""
    vocab_size = 32768
    pad,bos,eos = 0,1,2

    def encode(self,text):
        return [self.bos]+[x+3 for x in text.encode('utf8')]+[self.eos]

    def decode(self,ids):
        if any(x >= 259 or x < 0 for x in ids):
            raise ValueError('Synthetic benchmark IDs have no byte-text decoding')
        return bytes(x-3 for x in ids if x>=3).decode('utf8')


@dataclass
class FoundationState:
    config_hash: str
    positions: torch.Tensor
    layers: list

    def payload(self):
        return {'config_hash':self.config_hash,'positions':self.positions.detach().cpu(),
                'layers':[{k:v.detach().cpu() if isinstance(v,torch.Tensor) else v
                           for k,v in s.items()} if s else None for s in self.layers]}

    @classmethod
    def from_payload(cls,payload,config,device='cpu'):
        if payload['config_hash'] != config.fingerprint() or len(payload['layers']) != config.layers:
            raise ValueError('Inference state belongs to a different configuration')
        return cls(payload['config_hash'],payload['positions'].to(device),[
            {k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in s.items()}
            if s else None for s in payload['layers']])

    def bytes_by_kind(self):
        out={'KV':0,'recurrent':0,'conv':0,'bookkeeping':self.positions.numel()*self.positions.element_size()}
        for s in self.layers:
            if not s:continue
            for name,x in s.items():
                if not isinstance(x,torch.Tensor):continue
                kind={'k':'KV','v':'KV','matrix':'recurrent','conv':'conv'}.get(name,'bookkeeping')
                out[kind]+=x.numel()*x.element_size()
        return out


class RMSNorm(nn.Module):
    def __init__(self,width,eps=1e-6):
        super().__init__();self.weight=nn.Parameter(torch.ones(width));self.eps=eps

    def forward(self,x):
        z=x if x.dtype==torch.float64 else x.float()
        y=z*torch.rsqrt(z.square().mean(-1,keepdim=True)+self.eps)
        return (y*self.weight).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self,d,m):
        super().__init__();self.up=nn.Linear(d,m,bias=False)
        self.gate=nn.Linear(d,m,bias=False);self.down=nn.Linear(m,d,bias=False)

    def forward(self,x):
        return self.down(F.silu(self.gate(x))*self.up(x))


def _rotate(x,cos,sin):
    left,right=x.chunk(2,dim=-1)
    return x*cos + torch.cat((-right,left),dim=-1)*sin


class GQA(nn.Module):
    def __init__(self,c):
        super().__init__();self.c=c;self.q=nn.Linear(c.d,c.d,bias=False)
        self.k=nn.Linear(c.d,c.kv_heads*c.head,bias=False)
        self.v=nn.Linear(c.d,c.kv_heads*c.head,bias=False)
        self.out=nn.Linear(c.d,c.d,bias=False)
        self.qnorm=RMSNorm(c.head,c.norm_eps);self.knorm=RMSNorm(c.head,c.norm_eps)

    def forward(self,x,rope,valid=None,cache=None,reset=None,**_):
        B,T,D=x.shape;c=self.c;H=D//c.head
        q=self.qnorm(self.q(x).view(B,T,H,c.head)).transpose(1,2)
        k=self.knorm(self.k(x).view(B,T,c.kv_heads,c.head)).transpose(1,2)
        v=self.v(x).view(B,T,c.kv_heads,c.head).transpose(1,2)
        cos,sin=rope;q=_rotate(q,cos,sin);k=_rotate(k,cos,sin)
        old=0;key_valid=valid
        if cache is not None:
            old=cache['k'].shape[2]
            old_valid=cache['valid']
            if reset is not None:
                if old_valid is None:old_valid=torch.ones(B,old,device=x.device,dtype=torch.bool)
                old_valid=old_valid & ~reset[:,None]
            k=torch.cat((cache['k'],k),dim=2);v=torch.cat((cache['v'],v),dim=2)
            if old_valid is not None or valid is not None:
                if old_valid is None:old_valid=torch.ones(B,old,device=x.device,dtype=torch.bool)
                new_valid=valid if valid is not None else torch.ones(B,T,device=x.device,dtype=torch.bool)
                key_valid=torch.cat((old_valid,new_valid),dim=1)
        causal=old==0
        mask=None
        if key_valid is not None or (old>0 and T>1):
            mask=torch.arange(old+T,device=x.device)[None,:] <= (old+torch.arange(T,device=x.device))[:,None]
            mask=mask[None,None,:,:]
            if key_valid is not None:mask=mask & key_valid[:,None,None,:]
            if valid is not None:mask=mask & valid[:,None,:,None]
            causal=False
        context=nullcontext()
        if x.is_cuda:
            from torch.nn.attention import SDPBackend,sdpa_kernel
            chosen=SDPBackend.FLASH_ATTENTION if mask is None and q.dtype in (torch.float16,torch.bfloat16) else SDPBackend.MATH
            context=sdpa_kernel(chosen)
        with context:
            y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=causal,
                                             dropout_p=0.0,enable_gqa=True)
        y=self.out(y.transpose(1,2).reshape(B,T,D))
        if valid is not None:y=y*valid[...,None]
        return y,{'k':k,'v':v,'valid':key_valid}


class GDN(nn.Module):
    def __init__(self,c):
        super().__init__();self.c=c;H=c.d//c.head
        for name in ('q','k','v','gate','out'):
            setattr(self,name,nn.Linear(c.d,c.d,bias=False))
        self.a=nn.Linear(c.d,H,bias=False);self.b=nn.Linear(c.d,H,bias=False)
        self.A_log=nn.Parameter(torch.full((H,),-2.302585093))
        self.dt_bias=nn.Parameter(torch.full((H,),-3.0))
        self.conv_weight=nn.Parameter(torch.empty(3*c.d,1,c.conv))
        nn.init.normal_(self.conv_weight,std=.1)
        self.outnorm=RMSNorm(c.head,c.norm_eps)

    def _apply(self,fn):
        sensitive={name:getattr(self,name).detach() for name in ('A_log','dt_bias')}
        super()._apply(fn)
        for name,old in sensitive.items():
            parameter=getattr(self,name)
            parameter.data=old.to(device=parameter.device,dtype=torch.float32)
        return self

    def forward(self,x,rope=None,valid=None,cache=None,reset=None,backend='reference'):
        B,T,D=x.shape;c=self.c;H=D//c.head
        history=x.new_zeros(B,3*D,c.conv-1) if cache is None else cache['conv']
        matrix=None if cache is None else cache['matrix']
        if reset is not None:
            history=history*~reset[:,None,None]
            if matrix is not None:matrix=matrix*~reset[:,None,None,None]
        raw=torch.cat((self.q(x),self.k(x),self.v(x)),dim=-1).transpose(1,2)
        if valid is not None:raw=raw*valid[:,None,:]
        combined=torch.cat((history,raw),dim=-1)
        mixed=F.silu(F.conv1d(combined,self.conv_weight,groups=3*D)).transpose(1,2)
        q,k,v=[a.view(B,T,H,c.head) for a in mixed.chunk(3,dim=-1)]
        q,k=[F.normalize(a.float() if a.dtype!=torch.float64 else a,dim=-1,eps=c.key_eps).to(a.dtype) for a in (q,k)]
        log_alpha=-self.A_log.float().exp()*F.softplus(self.a(x).float()+self.dt_bias.float())
        beta=2*torch.sigmoid(self.b(x).float())
        if valid is not None:
            log_alpha=log_alpha*valid[...,None];beta=beta*valid[...,None]
        o,new_matrix=execute(q,k,v,log_alpha,beta,matrix,mode=backend,output_state=True)
        gate=self.gate(x).view(B,T,H,c.head)
        y=self.out((self.outnorm(o.to(x.dtype))*F.silu(gate)).reshape(B,T,D))
        if valid is not None:
            y=y*valid[...,None]
            n=valid.sum(1)
            indices=n[:,None,None]+torch.arange(c.conv-1,device=x.device)[None,None,:]
            history=combined.gather(-1,indices.expand(B,3*D,c.conv-1))
        else:history=combined[:,:,-(c.conv-1):].clone()
        return y,{'matrix':new_matrix,'conv':history}


class Block(nn.Module):
    def __init__(self,c,index):
        super().__init__();self.mixnorm=RMSNorm(c.d,c.norm_eps);self.ffnorm=RMSNorm(c.d,c.norm_eps)
        self.mixer=GDN(c) if c.family=='B' and index%4!=3 else GQA(c)
        self.ffn=SwiGLU(c.d,c.ffn)

    def forward(self,x,**kwargs):
        y,state=self.mixer(self.mixnorm(x),**kwargs);x=x+y
        x=x+self.ffn(self.ffnorm(x))
        if kwargs['valid'] is not None:x=x*kwargs['valid'][...,None]
        return x,state


class FoundationLM(nn.Module):
    def __init__(self,c):
        super().__init__();self.config=c;self.embedding=nn.Embedding(c.vocab,c.d)
        self.blocks=nn.ModuleList(Block(c,i) for i in range(c.layers))
        self.norm=RMSNorm(c.d,c.norm_eps);self.head=nn.Linear(c.d,c.vocab,bias=False)
        self.register_buffer('inv_freq',1/(c.rope_theta**(torch.arange(0,c.head,2).float()/c.head)),persistent=False)
        for module in self.modules():
            if isinstance(module,(nn.Linear,nn.Embedding)):nn.init.normal_(module.weight,std=.02)

    def _apply(self,fn):
        frequency=self.inv_freq
        super()._apply(fn)
        self.inv_freq=frequency.to(device=self.inv_freq.device,dtype=torch.float32)
        return self

    def forward(self,ids,state=None,lengths=None,reset=None,backend='reference',last_only=False):
        B,T=ids.shape;c=self.config
        if not T:raise ValueError('Empty input')
        if state is None:
            state=FoundationState(c.fingerprint(),torch.zeros(B,device=ids.device,dtype=torch.long),[None]*c.layers)
        if state.config_hash!=c.fingerprint() or state.positions.shape!=(B,):
            raise ValueError('Inference state/config/batch mismatch')
        positions=state.positions
        if reset is not None:
            reset=reset.to(device=ids.device,dtype=torch.bool)
            positions=torch.where(reset,0,positions)
        valid=None
        if lengths is not None:
            lengths=lengths.to(device=ids.device,dtype=torch.long)
            if lengths.shape!=(B,) or bool(((lengths<0)|(lengths>T)).any()):
                raise ValueError('Expected right-padded lengths in [0,T]')
            valid=torch.arange(T,device=ids.device)[None,:]<lengths[:,None]
        pos=positions[:,None]+torch.arange(T,device=ids.device)[None,:]
        angles=pos.float()[...,None]*self.inv_freq
        angles=torch.cat((angles,angles),dim=-1)
        x=self.embedding(ids)
        rope=(angles.cos().to(x.dtype)[:,None,:,:],angles.sin().to(x.dtype)[:,None,:,:])
        states=[]
        for i,block in enumerate(self.blocks):
            x,layer_state=block(x,rope=rope,valid=valid,cache=state.layers[i],reset=reset,backend=backend)
            states.append(layer_state)
        if last_only:x=x[:,-1:]
        logits=self.head(self.norm(x))
        if valid is not None:logits=logits*(valid[:,-1:] if last_only else valid)[...,None]
        return logits,FoundationState(c.fingerprint(),positions+(T if lengths is None else lengths),states)

    def document_forward(self,ids,boundaries,backend='reference'):
        """Packed documents with synchronous boundaries across rows; reset all state."""
        cuts=[0]+list(boundaries)+[ids.shape[1]]
        if cuts != sorted(set(cuts)):raise ValueError('Boundaries must be unique/internal/sorted')
        outputs=[]
        for a,b in zip(cuts,cuts[1:]):outputs.append(self(ids[:,a:b],backend=backend)[0])
        return torch.cat(outputs,dim=1)
