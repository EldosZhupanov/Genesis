"""CPU-only actual-entrypoint integration. No real CUDA/FLA/Triton imports."""
import os
from contextlib import ExitStack
from unittest.mock import patch
import time
import types

def execute(output,started):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CPU mock requires CUDA_VISIBLE_DEVICES empty')
    import torch
    from genesis.foundation_gdn import scan
    from tools import foundation_bf16_001 as gate
    if torch.cuda.is_initialized():raise RuntimeError('Unexpected CUDA context')
    output.mkdir(parents=True,exist_ok=True)
    (output/'CPU_MOCK_ONLY.txt').write_text('CPU mock evidence; no GPU qualification.\n')
    fault=os.environ.get('GENESIS_BF16_CPU_FAULT','');free=5*2**30;total=6*2**30
    class Backend:
        def native(self):return {a:dict(memory_status=0,version_status=0,version_api_integer=13000,free_bytes=free,total_bytes=total,path='CPU_MOCK') for a in ('driver','runtime')}
        def call(self,*,q,k,v,g,beta,initial_state,**kw):
            if fault=='missing_gradient' and 'chunk_size' in kw:q=q.detach()
            a,b=scan(q,k,v,g,beta,initial_state);a=a.to(torch.bfloat16)
            if fault=='dtype':a=a.float()
            if fault=='shape':a=a[:,:-1]
            if fault=='nan':a=a*float('nan')
            if fault=='inf':a=a*float('inf')
            if fault=='mismatch':a=a*2
            return a,b
    class Event:
        def __init__(self,**kw):self.at=0
        def record(self):self.at=time.monotonic()
        def elapsed_time(self,end):return max((end.at-self.at)*1000,1e-6)
    with ExitStack() as stack:
        stack.enter_context(patch.object(torch.Tensor,'cuda',lambda self,*a,**kw:self.clone()))
        for name in ('init','reset_peak_memory_stats','synchronize','set_per_process_memory_fraction'):
            stack.enter_context(patch.object(torch.cuda,name,lambda *a,**kw:None))
        stack.enter_context(patch.object(torch.cuda,'mem_get_info',lambda:(free,total)))
        for name in ('memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved'):
            stack.enter_context(patch.object(torch.cuda,name,lambda:0))
        stack.enter_context(patch.object(torch.cuda,'get_device_properties',lambda _:types.SimpleNamespace(name='RTX4050 CPU MOCK',uuid=gate.settings()['expected_gpu_uuid'],major=8,minor=9,total_memory=total)))
        stack.enter_context(patch.object(torch.cuda,'Event',Event))
        if fault=='save':stack.enter_context(patch.object(torch,'save',lambda *a,**kw:(_ for _ in ()).throw(OSError('Injected save failure'))))
        if fault=='journal':stack.enter_context(patch.object(gate.eventlog,'append',lambda *a,**kw:(_ for _ in ()).throw(TypeError('Injected journal failure'))))
        code=gate.worker(output,started,backend=Backend())
    if torch.cuda.is_initialized():raise RuntimeError('Mock initialized CUDA')
    import sys
    if 'fla' in sys.modules or 'triton' in sys.modules:raise RuntimeError('Mock imported third-party GPU code')
    return code
