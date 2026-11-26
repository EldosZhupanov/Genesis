"""CPU-only BF16 rounding/gradient diagnostic at full parameter counts.

Not GPU evidence and not a route around the retained FP32 streaming failure.
One fixed initialization seed; no optimizer, weight updates or experimental seeds.
"""
import gc
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CPU only')
import torch
from torch.nn import functional as F
from genesis.foundation import FoundationConfig
from genesis.foundation_model004 import Model004,Operator004,weight_hash
from genesis.foundation_gdn import scan

torch.set_num_threads(2)
records=[]
for family in ('A','B'):
    torch.manual_seed(40004)
    model=Model004(FoundationConfig.scale_s(family)).bfloat16().eval()
    trace=[]
    def mock(**kw):
        out,state=scan(*[kw[n] for n in ('q','k','v','g','beta','initial_state')])
        return out.to(kw['v'].dtype),state
    op=Operator004(mock,mock,cpu_mock=True,trace=trace)
    for block in model.blocks:
        if hasattr(block.mixer,'operator'):block.mixer.operator=op
    reference=Model004(FoundationConfig.scale_s(family),independent_attention=True)
    reference.load_state_dict(model.state_dict())  # identical quantized weights, promoted FP32
    ids=((torch.arange(10).reshape(1,10)*37+11)%32768).long()
    actual,_=model(ids[:,:9],backend='fla_chunk');expected,_=reference(ids[:,:9],backend='oracle_chunk')
    loss=F.cross_entropy(actual.float().flatten(0,1),ids[:,1:].flatten())
    ref_loss=F.cross_entropy(expected.float().flatten(0,1),ids[:,1:].flatten())
    loss.backward();ref_loss.backward()
    rel=lambda a,b:float((a.detach().double()-b.detach().double()).norm()/b.detach().double().norm().clamp_min(1e-30))
    names=['embedding.weight','head.weight','norm.weight','blocks.0.ffn.down.weight','blocks.0.mixer.q.weight']
    if family=='B':names+=['blocks.0.mixer.a.weight','blocks.0.mixer.b.weight','blocks.0.mixer.A_log','blocks.0.mixer.dt_bias','blocks.3.mixer.k.weight']
    params=dict(model.named_parameters());refs=dict(reference.named_parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params.values())
    types={}
    for p in params.values():types[str(p.dtype)]=types.get(str(p.dtype),0)+p.numel()*p.element_size()
    records.append(dict(family=family,scope='CPU BF16 arithmetic vs FP32 independent attention/triangular, quantized identical weights',
        weight_sha256=weight_hash(model),parameter_bytes_by_dtype=types,
        logits_relative_l2=rel(actual,expected),logits_max_abs=float((actual.detach().double()-expected.detach().double()).abs().max()),
        ce_loss=float(loss.detach()),reference_ce_loss=float(ref_loss.detach()),
        all_parameter_connectivity_finite=True,
        selected_gradient_relative_l2={n:rel(params[n].grad,refs[n].grad) for n in names},
        selected_gradient_nonzero={n:bool(params[n].grad.norm()>0) for n in names},
        operator_trace=trace,
        qualification='DIAGNOSTIC_ONLY_NOT_GPU_PASS'))
    del model,reference,actual,expected,params,refs,loss,ref_loss
    gc.collect()
assert not torch.cuda.is_initialized() and 'fla' not in sys.modules and 'triton' not in sys.modules
with Path(sys.argv[1]).open('x') as f:json.dump(dict(records=records,cuda_initialized=False),f,indent=2);f.write('\n')
