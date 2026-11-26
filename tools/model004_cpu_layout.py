"""CPU-observed scale-S dtype/stride ledger; no GPU compatibility assertion."""
import gc
import json
import os
from pathlib import Path
import sys
from dataclasses import asdict
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CPU only')
import torch
from torch.nn import functional as F
from genesis.foundation import FoundationConfig
from genesis.foundation_model004 import Model004,Operator004,tensor_description,storage_accounting,configuration_record
from genesis.foundation_gdn import scan

torch.set_num_threads(2)
records=[]
for family in ('A','B'):
    torch.manual_seed(40004);trace=[];attention=[]
    def call(**kw):
        o,s=scan(*[kw[n] for n in ('q','k','v','g','beta','initial_state')])
        return o.to(kw['v'].dtype),s
    op=Operator004(call,call,cpu_mock=True,trace=trace)
    model=Model004(FoundationConfig.scale_s(family),operator=op).bfloat16().eval()
    original=F.scaled_dot_product_attention
    def observed(q,k,v,**kw):
        attention.append(dict(q=tensor_description(q),k=tensor_description(k),v=tensor_description(v),
                              mask=tensor_description(kw['attn_mask']),is_causal=kw['is_causal'],enable_gqa=kw['enable_gqa']))
        return original(q,k,v,**kw)
    F.scaled_dot_product_attention=observed
    try:
        with torch.no_grad():out,state=model(((torch.arange(9).reshape(1,9)*37+11)%32768).long(),backend='fla_chunk')
    finally:F.scaled_dot_product_attention=original
    records.append(dict(family=family,scope='CPU-observed layouts, not GPU kernel qualification',
                        configuration=dict(config=asdict(model.config),parameters=sum(p.numel() for p in model.parameters())),
                        parameters={name:tensor_description(p) for name,p in model.named_parameters()},
                        buffers={name:tensor_description(p) for name,p in model.named_buffers()},
                        logits=tensor_description(out),attention=attention,gdn=trace,state=storage_accounting(state)))
    del model,out,state
    gc.collect()
assert not torch.cuda.is_initialized() and 'fla' not in sys.modules and 'triton' not in sys.modules
with Path(sys.argv[1]).open('x') as f:json.dump(dict(records=records,cuda_initialized=False),f,indent=2);f.write('\n')
