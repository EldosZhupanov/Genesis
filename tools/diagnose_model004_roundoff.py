"""CPU-only finite-precision diagnosis, never turns a failed check into PASS."""
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CPU only')
import torch
from genesis.foundation import FoundationConfig
from genesis.foundation_model004 import Model004,weight_hash


def measure(model,ids,label):
    blocks=[];mode='full'
    def hook(i):
        def append(module,args,result):
            if mode=='full':blocks.append(dict(layer=i,full=result[0].detach().clone(),parts=[]))
            else:blocks[i]['parts'].append(result[0].detach().clone())
        return append
    handles=[b.register_forward_hook(hook(i)) for i,b in enumerate(model.blocks)]
    with torch.no_grad():
        out,state=model(ids)
        mode='token';s=None;parts=[]
        for i in range(ids.shape[1]):
            o,s=model(ids[:,i:i+1],s);parts.append(o)
        actual=torch.cat(parts,1)
    for h in handles:h.remove()
    torch.save(dict(scope='CPU-only roundoff diagnostic',full=out,tokens=actual,
                    layers=blocks,full_state=state.payload(),token_state=s.payload()),
               Path(sys.argv[1]).with_name(Path(sys.argv[1]).stem+'_'+label+'.pt'))
    def metrics(a,b):
        a,b=a.double(),b.double();delta=a-b
        return dict(max_abs=float(delta.abs().max()),relative_l2=float(delta.norm()/b.norm().clamp_min(1e-30)),
                    failed_at_original_tolerance=int((delta.abs()>2e-5+2e-4*b.abs()).sum()))
    return dict(logits=metrics(actual,out),layers=[dict(layer=r['layer'],**metrics(torch.cat(r['parts'],1),r['full'])) for r in blocks],
                state=[dict(layer=i,**metrics(s.layers[i]['matrix'],state.layers[i]['matrix']))
                       for i in range(model.config.layers) if 'matrix' in state.layers[i]])


torch.set_num_threads(2);torch.manual_seed(40004)
m=Model004(FoundationConfig.scale_s('B')).eval()
ids=((torch.arange(9).reshape(1,9)*37+11)%32768).long()
record=dict(scope='CPU numerical diagnosis, not retrospective relaxation or GPU evidence',weight_sha256=weight_hash(m),FP32=measure(m,ids,'fp32'))
m.double();record['FP64_tensor_path_mixed_FP32_gates_RoPE']=measure(m,ids,'fp64_tensor')
record['interpretation']='FP64 tensor path still uses original FP32 gates/RoPE, not a full FP64 mathematical oracle; no changed acceptance threshold.'
record['cuda_initialized']=torch.cuda.is_initialized()
with Path(sys.argv[1]).open('x') as f:json.dump(record,f,indent=2);f.write('\n')
