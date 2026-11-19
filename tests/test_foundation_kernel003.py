"""CPU-only gate checks; importing the tool never imports CUDA/FLA."""
import ast
import json
import subprocess
import sys

import pytest
import torch

from tools.foundation_kernel003 import EXP, cases, config, error_metrics, inputs, memory_estimate, objective, require_ready_contract
from genesis.foundation_gdn import scan, triangular_chunk


def test_complete_matrix_memory_and_immutable_budgets():
    c=config();matrix=list(cases())
    assert len(matrix)==32 and len({x['id'] for x in matrix})==32
    assert sum(x['gradient'] for x in matrix)==4
    assert c['budget_s']==300 and c['max_additional_allocated_bytes']==256*2**20
    for t in c['T']:
        for d in (2,4):
            estimate=memory_estimate(t,d)
            assert estimate['triton_autotune_l2_flush_bytes']==256*2**20
            assert estimate['estimated_allocated_bound_bytes']>256*2**20
            assert estimate['estimated_allocated_bound_bytes']<512*2**20
    assert c['matrix']==matrix


def test_static_memory_gate_blocks_both_gpu_entrypoints_before_import(tmp_path):
    from tools.foundation_kernel003 import run,worker
    for invoke in (require_ready_contract,lambda:run(tmp_path/'no_run'),lambda:worker(tmp_path,0)):
        with pytest.raises(RuntimeError,match='BLOCKED_STATIC_MEMORY'):invoke()
    assert not (tmp_path/'no_run').exists()


def test_parent_cannot_accept_go_after_timeout_or_external_failure():
    from tools.foundation_kernel003 import reconcile
    clean=dict(exit_code=0,SIGTERM=False,SIGKILL=False,elapsed_s=20)
    assert reconcile(dict(OVERALL_KERNEL_GATE='GO'),clean)['OVERALL_KERNEL_GATE']=='GO'
    for patch in (dict(exit_code=-9),dict(SIGTERM=True),dict(elapsed_s=301),dict(external_error='timeout')):
        assert reconcile(dict(OVERALL_KERNEL_GATE='GO'),clean|patch)['OVERALL_KERNEL_GATE']=='PARTIAL'


@pytest.mark.parametrize('regime',['unit','negative'])
@pytest.mark.parametrize('dtype',['fp32','bf16'])
def test_input_semantics_and_independent_oracle_gradients(regime,dtype):
    case=next(x for x in cases() if x['T']==16 and x['state']=='nonzero' and x['regime']==regime and x['dtype']==dtype)
    a=inputs(case);b=inputs(case)
    assert all(torch.equal(x,y) for x,y in zip(a,b))
    assert (a[3]<0).all() and (a[4]>0).all() and (a[4]<(1 if regime=='unit' else 2)).all()
    if regime=='negative':assert (a[4]>1).any()
    assert a[0].dtype==(torch.float32 if dtype=='fp32' else torch.bfloat16)
    assert all(x.dtype==torch.float32 for x in a[3:])
    z=[x.double().requires_grad_(True) for x in a]
    o,s=scan(*z);p,h=triangular_chunk(*z,chunk_size=3)
    assert torch.allclose(o,p,atol=1e-10,rtol=1e-9)
    assert torch.allclose(s,h,atol=1e-10,rtol=1e-9)
    ag=torch.autograd.grad(objective(o,s),z);bg=torch.autograd.grad(objective(p,h),z)
    assert all(torch.allclose(x,y,atol=1e-10,rtol=1e-8) for x,y in zip(ag,bg))


def test_numerical_gate_rejects_errors_and_nonfinite():
    t=dict(atol=1e-5,rtol=1e-4)
    x=torch.arange(10,dtype=torch.float32)
    assert error_metrics(x,x,t)['pass_']
    assert not error_metrics(x+1,x,t)['pass_']
    assert not error_metrics(x*float('nan'),x,t)['pass_']
    assert error_metrics(x,x,dict(atol=0.,rtol=0.))['max_tolerance_ratio']==0


def test_cli_help_and_no_top_level_thirdparty_import():
    source=EXP.parents[1]/'tools/foundation_kernel003.py'
    tree=ast.parse(source.read_text())
    for node in tree.body:
        if isinstance(node,ast.Import):assert all(x.name not in ('torch','triton','fla') for x in node.names)
    result=subprocess.run([sys.executable,str(source),'--help'],capture_output=True,text=True,timeout=5)
    assert result.returncode==0 and 'preflight' in result.stdout


def test_frozen_preflight_hashes_and_references():
    from tools.foundation_kernel003 import sha
    index=json.loads((EXP/'preflight/INDEX.json').read_text())
    assert index['status']=='CPU_PREFLIGHT_PASS'
    for case in index['cases']:
        file=EXP/'preflight'/(case['id']+'.pt')
        assert sha(file)==case['sha256']
        saved=torch.load(file,weights_only=True)
        o,s=scan(*[x.double() for x in saved['inputs']])
        assert torch.equal(o,saved['output']) and torch.equal(s,saved['state'])
