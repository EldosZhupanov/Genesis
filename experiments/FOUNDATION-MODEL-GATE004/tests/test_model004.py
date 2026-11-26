"""CPU-only correctness and explicit unsupported-mode controls."""
import io
import json
from dataclasses import replace
import pytest
import torch
from genesis.foundation import FoundationConfig, FoundationLM, FoundationState
from genesis.foundation_gdn import scan
from genesis.foundation_model004 import Model004, Operator004, configuration_record, weight_hash, storage_accounting


@pytest.fixture(autouse=True)
def cpu():
    torch.set_num_threads(2)
    torch.manual_seed(40004)


def tiny(family):
    return FoundationConfig(family=family,vocab=64,d=32,layers=4,head=8,kv_heads=1,ffn=64)


@pytest.mark.parametrize('family',['A','B'])
def test_identical_architecture_and_initialized_weights(family):
    torch.manual_seed(40004);a=FoundationLM(tiny(family))
    torch.manual_seed(40004);b=Model004(tiny(family))
    assert weight_hash(a)==weight_hash(b)
    ids=torch.arange(13).reshape(1,13)
    torch.testing.assert_close(a(ids)[0],b(ids)[0],atol=0,rtol=0)
    assert configuration_record(family)['parameters']=={'A':69744640,'B':68693584}[family]


@pytest.mark.parametrize('family',['A','B'])
def test_independent_reference_streaming_masks_resets(family):
    m=Model004(tiny(family));r=Model004(tiny(family),independent_attention=True)
    r.load_state_dict(m.state_dict());ids=torch.arange(34).reshape(2,17)%64
    with torch.no_grad():
        out,s=m(ids);gold,_=r(ids,backend='oracle_chunk')
        torch.testing.assert_close(out,gold,atol=2e-5,rtol=2e-4)
        for mode in ['reference','oracle_chunk']:
            first,st=m(ids[:,:7],backend=mode);tail,st=m(ids[:,7:],st,backend=mode)
            torch.testing.assert_close(torch.cat((first,tail),1),out,atol=2e-5,rtol=2e-4)
        lengths=torch.tensor([0,11]);o,p=m(ids,lengths=lengths)
        assert o[0].count_nonzero()==0 and o[1,11:].count_nonzero()==0
        token=torch.tensor([[31],[32]]);res,_=m(token,p)
        for row,n in enumerate(lengths):
            expected=m(torch.cat((ids[row:row+1,:n],token[row:row+1]),1))[0][:,-1:]
            torch.testing.assert_close(res[row:row+1],expected,atol=2e-5,rtol=2e-4)
        # Reset one row, preserve the other row and its position offset.
        o,_=m(token,s,reset=torch.tensor([True,False]))
        torch.testing.assert_close(o[:1],m(token[:1])[0],atol=2e-5,rtol=2e-4)
        torch.testing.assert_close(o[1:],m(torch.cat((ids[1:],token[1:]),1))[0][:,-1:],atol=2e-5,rtol=2e-4)
        data=io.BytesIO();torch.save(s.payload(),data);data.seek(0)
        restored=FoundationState.from_payload(torch.load(data,weights_only=True),m.config)
        torch.testing.assert_close(m(token,s)[0],m(token,restored)[0],atol=0,rtol=0)
        desc=storage_accounting(s)
        assert desc['unique_storage_bytes']>=sum(desc['logical_by_kind'].values())
        with pytest.raises(ValueError):m(ids,lengths=lengths,last_only=True)
        with pytest.raises(ValueError):m(ids,reset=torch.tensor([True]))


def mock(**kw):
    a,b=scan(*[kw[n] for n in ('q','k','v','g','beta','initial_state')])
    return a.to(kw['v'].dtype),b


def operator_inputs():
    q=torch.ones(1,3,2,8,dtype=torch.bfloat16)/8**.5
    return [q,q.clone(),q.clone(),torch.full((1,3,2),-.01),torch.ones(1,3,2),None]


def test_adapter_dtype_stride_and_no_fallback():
    xs=operator_inputs();op=Operator004(mock,mock,cpu_mock=True)
    out,state=op(*xs,'fla_chunk')
    assert out.dtype==torch.bfloat16 and state.dtype==torch.float32
    assert all(d is None or d['contiguous'] for d in op.trace[0]['after'])
    with pytest.raises(ValueError):Operator004(mock,mock)(*xs,'fla_chunk')
    with pytest.raises(ValueError):op(*xs,'fla_recurrent')
    with torch.no_grad():op(*xs,'fla_recurrent')
    xs[3]=xs[3].bfloat16()
    with pytest.raises(ValueError):op(*xs,'fla_chunk')


@pytest.mark.parametrize('fault',['nan','inf','dtype','shape'])
def test_invalid_operator_outputs_block(fault):
    def bad(**kw):
        o,s=mock(**kw)
        if fault=='nan':o=o*float('nan')
        if fault=='inf':o=o*float('inf')
        if fault=='dtype':o=o.float()
        if fault=='shape':o=o[:,:-1]
        return o,s
    with pytest.raises(ValueError):Operator004(bad,bad,cpu_mock=True)(*operator_inputs(),'fla_chunk')


def test_fp32_sensitive_scalars_and_bf16_projected_inputs():
    model=Model004(tiny('B')).bfloat16()
    assert model.inv_freq.dtype==torch.float32
    for block in model.blocks:
        if hasattr(block.mixer,'A_log'):
            m=block.mixer
            assert m.A_log.dtype==m.dt_bias.dtype==torch.float32
            assert m.a.weight.dtype==m.b.weight.dtype==torch.bfloat16
    with torch.no_grad():
        out,state=model(torch.tensor([[3,9,17]]))
    assert out.dtype==torch.bfloat16
    assert all(layer['matrix'].dtype==torch.float32 for layer in state.layers if 'matrix' in layer)
