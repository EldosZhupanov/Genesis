"""CPU-only logging integration; fake CUDA/FLA values are NOT GPU evidence."""
import ast
import inspect
import json
import os
import sys
import time
import types
from pathlib import Path

import pytest
from tools import foundation_eventlog_repair_proposal as repair
from tools import foundation_fp32_backward001 as frozen
from tools import foundation_fp32_backward002 as gate002


def inherited_save_helpers(output,logger):
    # Execute the actual frozen nested emit/save functions, no mirrored copy.
    tree=ast.parse(inspect.getsource(frozen.worker))
    helpers=[x for x in tree.body[0].body if isinstance(x,ast.FunctionDef) and x.name in ('emit','save')]
    class FakeTorch:
        @staticmethod
        def save(data,path):path.write_text(json.dumps(data))
    namespace=dict(output=output,append=logger,torch=FakeTorch,sha=frozen.sha)
    exec(compile(ast.Module(body=helpers,type_ignores=[]),'<frozen-worker-save-helpers>','exec'),namespace)
    return namespace['save']


def test_frozen_save_emit_bug_reproduces_before_backward(tmp_path):
    save=inherited_save_helpers(tmp_path,frozen.append)
    with pytest.raises(TypeError,match="multiple values for argument 'path'"):save('forward.pt',dict(output='MOCK'))
    assert (tmp_path/'witnesses/forward.pt').exists()
    assert not (tmp_path/'events.jsonl').exists()


def test_repaired_logger_runs_same_save_emit_chain(tmp_path):
    save=inherited_save_helpers(tmp_path,repair.append);save('forward.pt',dict(output='MOCK'))
    record=json.loads((tmp_path/'events.jsonl').read_text())
    assert record['source']=='worker' and record['stage']=='witness'
    assert record['path']=='witnesses/forward.pt'
    assert record['sha256']==frozen.sha(tmp_path/record['path'])


@pytest.mark.parametrize('key',['source','stage','pid','monotonic_ns'])
def test_reserved_envelope_payload_rejected(tmp_path,key):
    with pytest.raises(ValueError,match='Reserved event envelope'):repair.append(tmp_path/'x','s','t',**{key:'OVERRIDE'})
    assert not (tmp_path/'x').exists()


def test_payload_path_and_routing_names_do_not_collide(tmp_path):
    p=tmp_path/'events';repair.append(p,'s','t',path='witness',event_file='payload')
    record=json.loads(p.read_text());assert record['path']=='witness' and record['event_file']=='payload'


def test_actual_frozen_worker_cpu_mock_end_to_end(tmp_path,monkeypatch):
    # All CUDA entrypoints are replaced before worker is invoked; CPU tensors and
    # the reference scan stand in for the operator. These timings are fake GPU
    # plumbing and are never saved as campaign measurements.
    import torch
    from genesis.foundation_gdn import scan
    assert not torch.cuda.is_initialized()
    out=tmp_path/'MOCK_CPU_ONLY';out.mkdir()
    monkeypatch.setenv('GENESIS_FP32_PARENT_PID',str(os.getppid()))
    monkeypatch.setattr(frozen.os,'getpgrp',lambda:os.getpid())
    monkeypatch.setattr(frozen,'DESIGN',gate002.DESIGN)
    monkeypatch.setattr(frozen,'settings',gate002.settings)
    monkeypatch.setattr(frozen,'append',repair.append)
    monkeypatch.setattr(frozen,'native_queries',lambda:dict(scope='MOCK_CPU_ONLY_NO_CUDA_API'))
    monkeypatch.setattr(torch.Tensor,'cuda',lambda self,*a,**k:self.clone())
    for name in ('init','reset_peak_memory_stats','set_per_process_memory_fraction','synchronize'):
        monkeypatch.setattr(torch.cuda,name,lambda *a,**k:None)
    monkeypatch.setattr(torch.cuda,'is_initialized',lambda:True)
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda:(5*2**30,6*2**30))
    for name in ('memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved'):
        monkeypatch.setattr(torch.cuda,name,lambda:0)
    monkeypatch.setattr(torch.cuda,'get_device_properties',lambda _:types.SimpleNamespace(name='MOCK_CPU',uuid='MOCK',major=8,minor=9,total_memory=6*2**30))
    class FakeEvent:
        def __init__(self,**kw):self.at=0
        def record(self):self.at=time.monotonic()
        def elapsed_time(self,end):return max(.000001,(end.at-self.at)*1000)
    monkeypatch.setattr(torch.cuda,'Event',FakeEvent)
    fake=types.ModuleType('fla.ops.gated_delta_rule');fake.__file__=__file__
    def cpu_operator(*,q,k,v,g,beta,initial_state,**kw):return scan(q,k,v,g,beta,initial_state)
    fake.chunk_gated_delta_rule=cpu_operator
    for name in ('fla','fla.ops'):
        module=types.ModuleType(name);module.__path__=[];monkeypatch.setitem(sys.modules,name,module)
    monkeypatch.setitem(sys.modules,'fla.ops.gated_delta_rule',fake)
    triton=types.ModuleType('triton');triton.__path__=[];triton.__version__='MOCK_NO_GPU'
    compiler=types.ModuleType('triton.compiler');compiler.compile=lambda *a,**k:None;triton.compiler=compiler
    monkeypatch.setitem(sys.modules,'triton',triton);monkeypatch.setitem(sys.modules,'triton.compiler',compiler)
    assert frozen.worker(out,time.monotonic())==0
    status=json.loads((out/'WORKER_SUMMARY.json').read_text())
    assert status['FP32_GATE']=='GO' # CPU mock result only, not a qualification.
    events=[json.loads(s) for s in (out/'events.jsonl').read_text().splitlines()]
    assert sum(x['stage']=='gradient_pass' for x in events)==4
    assert sum(x['stage']=='witness' for x in events)==9
    assert sum(x['stage']=='timing' for x in events)==4
    assert not any(x['stage']=='error' for x in events)
