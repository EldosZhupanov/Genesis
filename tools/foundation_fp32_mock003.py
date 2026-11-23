"""Full actual gate003 worker CPU mock, never a GPU qualification result."""
import json
import os
import sys
import time
import types
from unittest.mock import patch
from contextlib import ExitStack


def execute(output,started):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CPU mock requires CUDA_VISIBLE_DEVICES empty')
    import torch
    from genesis.foundation_gdn import scan
    from tools import foundation_fp32_backward003 as gate
    if torch.cuda.is_initialized():raise RuntimeError('CPU mock must not initialize CUDA')
    print('CPU_MOCK_ONLY_NO_GPU',flush=True)
    (output/'CPU_MOCK_ONLY.txt').write_text('All CUDA APIs and FLA kernels below are CPU mocks; no GPU evidence.\n')
    cfg=gate.settings();total=6*2**30;free=5*2**30
    native={k:dict(version_status=0,memory_status=0,version_api_integer=13000,free_bytes=free,total_bytes=total,path='MOCK_CPU') for k in ('driver','runtime')}
    class FakeEvent:
        def __init__(self,**kw):self.at=0
        def record(self):self.at=time.monotonic()
        def elapsed_time(self,end):return max(.000001,(end.at-self.at)*1000)
    fake=types.ModuleType('fla.ops.gated_delta_rule');fake.__file__=__file__
    def cpu_operator(*,q,k,v,g,beta,initial_state,**kw):return scan(q,k,v,g,beta,initial_state)
    fake.chunk_gated_delta_rule=cpu_operator
    triton=types.ModuleType('triton');triton.__path__=[];triton.__version__='MOCK_NO_GPU'
    compiler=types.ModuleType('triton.compiler');compiler.compile=lambda *a,**kw:None;triton.compiler=compiler
    modules={'fla.ops.gated_delta_rule':fake,'triton':triton,'triton.compiler':compiler}
    for name in ('fla','fla.ops'):
        module=types.ModuleType(name);module.__path__=[];modules[name]=module
    original_append=gate.repair.append
    def scoped_append(event_file,event_source,event_stage,/,**payload):
        if os.environ.get('GENESIS_CPU_MOCK_FAULT')=='journal' and event_stage=='witness':
            raise TypeError('CPU injected journal serialization failure')
        return original_append(event_file,event_source,event_stage,execution_scope='CPU_MOCK_NOT_GPU',**payload)
    with ExitStack() as stack:
        stack.enter_context(patch.dict(sys.modules,modules))
        stack.enter_context(patch.object(gate.prior,'NATIVE',lambda:native))
        stack.enter_context(patch.object(gate.repair,'append',scoped_append))
        stack.enter_context(patch.object(torch.Tensor,'cuda',lambda self,*a,**kw:self.clone()))
        for name in ('init','reset_peak_memory_stats','set_per_process_memory_fraction','synchronize'):
            stack.enter_context(patch.object(torch.cuda,name,lambda *a,**kw:None))
        stack.enter_context(patch.object(torch.cuda,'is_initialized',lambda:True))
        stack.enter_context(patch.object(torch.cuda,'mem_get_info',lambda:(free,total)))
        for name in ('memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved'):
            stack.enter_context(patch.object(torch.cuda,name,lambda:0))
        stack.enter_context(patch.object(torch.cuda,'get_device_properties',lambda _:types.SimpleNamespace(name='RTX4050 CPU MOCK',uuid=cfg['expected_gpu_uuid'],major=8,minor=9,total_memory=total)))
        stack.enter_context(patch.object(torch.cuda,'Event',FakeEvent))
        if os.environ.get('GENESIS_CPU_MOCK_FAULT')=='save':
            def save_error(*a,**kw):raise OSError('CPU injected witness save failure')
            stack.enter_context(patch.object(torch,'save',save_error))
        code=gate.worker(output,started)
    if torch.cuda.is_initialized():raise RuntimeError('CPU mock accidentally initialized CUDA')
    p=output/'WORKER_SUMMARY.json';status=json.loads(p.read_text());status['execution_scope']='CPU_MOCK_NOT_GPU'
    gate.prior.original.write(p,status)
    return code
