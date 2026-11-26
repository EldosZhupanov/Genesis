"""CPU-only instrumentation equivalence and fixed-value precision contracts."""
import os
import pytest
import torch
from genesis.foundation import FoundationConfig
from genesis.foundation_model004 import Model004,Operator004
from tools.model_precision001 import make_model,value_hash,metrics,Recorder


def c():return FoundationConfig(family='B',vocab=64,d=32,layers=4,head=8,kv_heads=1,ffn=64)


def test_P0_exact_existing_path_and_gradients():
    torch.set_num_threads(2);torch.manual_seed(40004)
    old=Model004(c()).bfloat16();new=make_model('B',config=c())
    ids=torch.tensor([[11,7,3,41]])
    a,_=old(ids);b,_=new(ids)
    torch.testing.assert_close(a,b,atol=0,rtol=0)
    a.float().square().mean().backward();b.float().square().mean().backward()
    for x,y in zip(old.parameters(),new.parameters()):
        torch.testing.assert_close(x.grad,y.grad,atol=0,rtol=0)


@pytest.mark.parametrize('islands',[['a'],['b'],['a','b'],['qk_core'],['conv'],['out_gate'],['residual'],['qk_core','residual']])
def test_policies_preserve_parameter_values_shapes_finite_gradients(islands):
    old=make_model('B',config=c());new=make_model('B',islands,config=c())
    assert value_hash(old)==value_hash(new)
    assert [p.shape for p in old.parameters()]==[p.shape for p in new.parameters()]
    out,state=new(torch.tensor([[3,19,17]]));out.float().square().mean().backward()
    assert torch.isfinite(out).all() and all(p.grad is not None and torch.isfinite(p.grad).all() for p in new.parameters())
    assert all(s['matrix'].dtype==torch.float32 for s in state.layers if 'matrix' in s)


def test_recorder_P0_is_noninterfering_and_true_double_gates():
    ids=torch.tensor([[3,9,13]])
    m=make_model('B',config=c());rec=Recorder();r=make_model('B',config=c(),recorder=rec)
    with torch.no_grad():torch.testing.assert_close(m(ids)[0],r(ids)[0],atol=0,rtol=0)
    assert 'blocks.0.mixer/matrix' in rec.joined()
    d=make_model('B',quantized=False,true_double=True,config=c())
    assert d.blocks[0].mixer.A_log.dtype==torch.float64
    assert d.inv_freq.dtype==torch.float64 and d(ids)[0].dtype==torch.float64


def test_metrics_denominator_and_dtype():
    a=torch.tensor([1.,2.],dtype=torch.bfloat16);b=torch.tensor([1.,1.])
    r=metrics(a,b)
    assert r['numerator_l2']==1 and r['reference_l2']==2**.5
    assert r['actual_dtype']=='torch.bfloat16' and r['reference_dtype']=='torch.float32'


@pytest.mark.parametrize('field',['g','initial_state'])
@pytest.mark.parametrize('value',[float('nan'),float('inf'),-float('inf')])
def test_prospective_nonfinite_prevalidation(field,value):
    from tools.precision_upstream_regressions001 import validate_finite_inputs
    xs=dict(q=torch.ones(1,3,2,8),k=torch.ones(1,3,2,8),v=torch.ones(1,3,2,8),g=torch.full((1,3,2),-.01),beta=torch.ones(1,3,2),initial_state=torch.zeros(1,2,8,8))
    xs[field].flatten()[0]=value
    with pytest.raises(ValueError):validate_finite_inputs(xs)
