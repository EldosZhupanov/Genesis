"""Canonical four models. HGM gate blends features; it does NOT skip compute.

SelectiveSSM is a simple input-dependent diagonal recurrence, not Mamba-2.
Local attention uses a dense masked implementation: no sparse-kernel claims.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class AttentionBlock(nn.Module):
    def __init__(self, width, heads, window=None):
        super().__init__()
        self.width, self.heads, self.window = width, heads, window
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3*width)
        self.out = nn.Linear(width, width)
        self.ffnorm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 4*width), nn.GELU(), nn.Linear(4*width, width))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b,t,3,self.heads,d//self.heads).permute(2,0,3,1,4)
        if self.window is None:
            a = F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.0)
        else:
            p = torch.arange(t,device=x.device)
            delta = p[:,None]-p[None,:]
            allowed = (delta >= 0) & (delta < self.window)
            a = F.scaled_dot_product_attention(q,k,v,attn_mask=allowed,dropout_p=0.0)
        x = x + self.out(a.transpose(1,2).reshape(b,t,d))
        return x + self.ff(self.ffnorm(x))


class GRUBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.cell = nn.GRU(width,width,batch_first=True)

    def forward(self,x):
        # No hidden state supplied => fresh zero state on each independent batch.
        y,_ = self.cell(self.norm(x))
        return x+y


class SelectiveSSMBlock(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.proj = nn.Linear(width,3*width)
        self.log_rate = nn.Parameter(torch.zeros(width))
        self.out = nn.Linear(width,width)

    def forward(self,x):
        drive,dt,read = self.proj(self.norm(x)).chunk(3,dim=-1)
        decay = torch.exp(-F.softplus(dt)*F.softplus(self.log_rate))
        drive = torch.tanh(drive)
        state = torch.zeros_like(drive[:,0])
        outputs = []
        for t in range(x.shape[1]):
            # Stable diagonal recurrence; eager reference, no custom scan kernel.
            state = decay[:,t]*state + (1-decay[:,t])*drive[:,t]
            outputs.append(torch.sigmoid(read[:,t])*state)
        return x+self.out(torch.stack(outputs,dim=1))


class HGMBlock(nn.Module):
    def __init__(self,width,heads,window):
        super().__init__()
        self.attention = AttentionBlock(width,heads,window)
        self.memory = GRUBlock(width)
        self.gate = nn.Linear(2*width,width)
        self.norm = nn.LayerNorm(width)

    def forward(self,x,ablation="learned"):
        attention = self.attention(x)
        memory = self.memory(x)
        if ablation == "attention_only":
            return self.norm(attention)
        if ablation == "memory_only":
            return self.norm(memory)
        if ablation == "fixed_half":
            gate = 0.5
        elif ablation == "learned":
            gate = torch.sigmoid(self.gate(torch.cat([attention,memory],dim=-1)))
        else:
            raise ValueError("unknown ablation")
        return self.norm(gate*attention+(1-gate)*memory)


FAMILIES = ("transformer", "gru", "selective_ssm", "hgm")


class RecallModel(nn.Module):
    def __init__(self,family,vocab,values,width=64,layers=2,heads=4,window=32,ablation="learned"):
        super().__init__()
        if family not in FAMILIES or width<4 or width%heads or layers<1 or window<1:
            raise ValueError("invalid model configuration")
        self.family,self.width,self.ablation = family,width,ablation
        self.embedding = nn.Embedding(vocab,width)
        make = {"transformer":lambda:AttentionBlock(width,heads),
                "gru":lambda:GRUBlock(width),
                "selective_ssm":lambda:SelectiveSSMBlock(width),
                "hgm":lambda:HGMBlock(width,heads,window)}[family]
        self.blocks = nn.ModuleList([make() for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Linear(width,values)

    def encode(self,tokens):
        if tokens.ndim != 2 or tokens.shape[1]<1:
            raise ValueError("expected nonempty [batch,time] token tensor")
        x = self.embedding(tokens)
        if self.family in ("transformer","hgm"):
            p = torch.arange(tokens.shape[1],device=x.device,dtype=x.dtype)[:,None]
            freq = torch.exp(torch.arange(0,self.width,2,device=x.device,dtype=x.dtype)*(-math.log(10000)/self.width))
            pe = torch.zeros((tokens.shape[1],self.width),device=x.device,dtype=x.dtype)
            pe[:,0::2]=torch.sin(p*freq);pe[:,1::2]=torch.cos(p*freq)
            x = x+pe
        for block in self.blocks:
            x = block(x,self.ablation) if self.family=="hgm" else block(x)
        return self.norm(x)

    def forward(self,tokens):
        return self.readout(self.encode(tokens)[:,-1])


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def match_widths(task,target,layers=2,heads=4,window=32):
    """Parameter matching only. No validation labels, timings or model selection."""
    selected={}
    with torch.device('meta'):
        for family in FAMILIES:
            candidates=[]
            for width in range(16,1025,4):
                m=RecallModel(family,task.vocab,task.values,width,layers,heads,window)
                count=parameter_count(m)
                candidates.append((abs(count-target),width,count))
            _,width,count=min(candidates)
            selected[family]={"width":width,"parameters":count,"relative_error":abs(count-target)/target}
    return selected
