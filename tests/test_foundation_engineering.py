"""CPU invariants. GPU operations are confined to the separate watched run."""
import io
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from genesis.foundation import ByteTokenizer,FoundationConfig,FoundationLM,FoundationState
from genesis.foundation_gdn import scan,triangular_chunk
from tools.foundation_costs import designs


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.manual_seed(12001);torch.set_num_threads(2)


def tiny(family):
    return FoundationConfig(family=family,vocab=64,d=32,layers=4,head=8,kv_heads=1,ffn=64)


def inputs(T=9,K=3,V=5,dtype=torch.float64):
    q,k=[F.normalize(torch.randn(2,T,2,K,dtype=dtype),dim=-1) for _ in range(2)]
    v=torch.randn(2,T,2,V,dtype=dtype)
    g=-torch.rand(2,T,2,dtype=dtype)*.2
    beta=torch.rand(2,T,2,dtype=dtype)*1.99
    initial=torch.randn(2,2,K,V,dtype=dtype)*.2
    return q,k,v,g,beta,initial


@pytest.mark.parametrize('C',[1,3,7])
def test_independent_triangular_chunk_and_initial_state(C):
    args=inputs();a,s=scan(*args);b,t=triangular_chunk(*args,chunk_size=C)
    torch.testing.assert_close(a,b,atol=1e-9,rtol=1e-7)
    torch.testing.assert_close(s,t,atol=1e-9,rtol=1e-7)


def test_gdn_gradcheck_and_independent_chunk_gradients():
    args=tuple(x[:1,:3,:1].clone() if i<5 else x[:1,:1].clone()
               for i,x in enumerate(inputs(T=3,K=2,V=3)))
    args=tuple(x.requires_grad_() for x in args)
    assert torch.autograd.gradcheck(lambda *a:scan(*a),args,eps=1e-6,atol=1e-5,rtol=1e-3)
    first=scan(*args);second=triangular_chunk(*args,chunk_size=2)
    da=torch.autograd.grad(sum(x.square().sum() for x in first),args,retain_graph=True)
    db=torch.autograd.grad(sum(x.square().sum() for x in second),args)
    for a,b in zip(da,db):torch.testing.assert_close(a,b,atol=1e-9,rtol=1e-7)


def test_selective_overwrite_and_orthogonal_preservation():
    k=torch.tensor([[1.,0.],[0.,1.],[1.,0.]]).view(1,3,1,2)
    v=torch.tensor([[2.,3.],[4.,5.],[7.,8.]]).view(1,3,1,2)
    _,s=scan(k,k,v,torch.zeros(1,3,1),torch.ones(1,3,1))
    torch.testing.assert_close(s[0,0],torch.tensor([[7.,8.],[4.,5.]]))
    a,s2=scan(k,k,v,torch.zeros(1,3,1),torch.zeros(1,3,1),s)
    torch.testing.assert_close(s,s2)


@pytest.mark.parametrize('family',['A','B'])
def test_full_token_chunk_causality_and_state_persistence(family):
    model=FoundationLM(tiny(family)).eval();ids=torch.randint(0,64,(2,9))
    with torch.no_grad():
        full,state=model(ids)
        token=[];s=None
        for t in range(9):
            o,s=model(ids[:,t:t+1],s);token.append(o)
        chunks=[];u=None
        for a,b in [(0,3),(3,7),(7,9)]:
            o,u=model(ids[:,a:b],u);chunks.append(o)
        for outputs in (torch.cat(token,1),torch.cat(chunks,1)):
            torch.testing.assert_close(full,outputs,atol=1e-5,rtol=1e-4)
        changed=ids.clone();changed[:,5:]=(changed[:,5:]+3)%64
        other,_=model(changed)
        torch.testing.assert_close(full[:,:5],other[:,:5],atol=1e-6,rtol=1e-5)
        assert not torch.equal(full[:,5:],other[:,5:])
        payload=io.BytesIO();torch.save(u.payload(),payload);payload.seek(0)
        restored=FoundationState.from_payload(torch.load(payload,weights_only=True),model.config)
        torch.testing.assert_close(model(ids[:,:1],u)[0],model(ids[:,:1],restored)[0],atol=0,rtol=0)
        with pytest.raises(ValueError):FoundationState.from_payload(restored.payload(),replace(model.config,ffn=96))
        assert state.bytes_by_kind()['KV']>0
        if family=='B':
            assert state.bytes_by_kind()['recurrent']==3*2*4*8*8*4
            for layer in state.layers:
                if 'conv' in layer:assert layer['conv'].untyped_storage().nbytes()==layer['conv'].numel()*4


@pytest.mark.parametrize('family',['A','B'])
def test_document_resets_and_per_row_reset(family):
    m=FoundationLM(tiny(family)).eval();ids=torch.randint(0,64,(2,11))
    with torch.no_grad():
        packed=m.document_forward(ids,[4,7])
        expected=torch.cat([m(ids[:,a:b])[0] for a,b in [(0,4),(4,7),(7,11)]],1)
        torch.testing.assert_close(packed,expected,atol=0,rtol=0)
        _,state=m(ids[:,:5]);reset=torch.tensor([True,False])
        partial,_=m(ids[:,5:],state,reset=reset)
        torch.testing.assert_close(partial[:1],m(ids[:1,5:])[0],atol=1e-5,rtol=1e-4)
        whole,_=m(ids[1:])
        torch.testing.assert_close(partial[1:],whole[:,5:],atol=1e-5,rtol=1e-4)


@pytest.mark.parametrize('family',['A','B'])
def test_right_padding_and_resume_preserve_all_states(family):
    m=FoundationLM(tiny(family)).eval();ids=torch.randint(0,64,(2,9));lengths=torch.tensor([5,8])
    with torch.no_grad():
        full,s=m(ids,lengths=lengths)
        for i,n in enumerate(lengths.tolist()):
            alone,a=m(ids[i:i+1,:n])
            torch.testing.assert_close(full[i:i+1,:n],alone,atol=1e-5,rtol=1e-4)
            assert torch.count_nonzero(full[i,n:])==0
        continuation=torch.randint(0,64,(2,1));continued,u=m(continuation,s)
        for i,n in enumerate(lengths.tolist()):
            expected,_=m(torch.cat((ids[i:i+1,:n],continuation[i:i+1]),1))
            torch.testing.assert_close(continued[i:i+1],expected[:,-1:],atol=1e-5,rtol=1e-4)
        _,empty=m(ids,lengths=torch.zeros(2,dtype=torch.long))
        recovered,_=m(continuation,empty)
        torch.testing.assert_close(recovered,m(continuation)[0],atol=1e-5,rtol=1e-4)


@pytest.mark.parametrize('family',['A','B'])
def test_all_parameter_gradients_and_model_finite_difference(family):
    m=FoundationLM(tiny(family));ids=torch.randint(0,64,(1,7))
    loss=m(ids)[0].square().mean();loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    p=m.head.weight;expected=p.grad[0,0].item();original=p[0,0].item();eps=1e-3
    with torch.no_grad():
        p[0,0]=original+eps;hi=m(ids)[0].square().mean().item()
        p[0,0]=original-eps;lo=m(ids)[0].square().mean().item();p[0,0]=original
    assert abs((hi-lo)/(2*eps)-expected) <= 1e-5+1e-2*abs(expected)


@pytest.mark.parametrize('family',['A','B'])
def test_scale_s_exact_parameter_count_without_allocation(family):
    with torch.device('meta'):m=FoundationLM(FoundationConfig.scale_s(family))
    expected=next(x.count()['total'] for x in designs() if x.family==family and x.scale=='S')
    assert sum(p.numel() for p in m.parameters())==expected


def test_tokenizer_utf8_and_invalid_backend():
    codec=ByteTokenizer();text='GENESIS: Қазақша, русский, English.'
    assert codec.decode(codec.encode(text))==text
    with pytest.raises(ValueError):codec.decode([1000])
    with pytest.raises(ValueError):
        from genesis.foundation_gdn import execute
        execute(*inputs()[:5],mode='fla_chunk')


def test_dtype_conversion_preserves_rotary_frequencies_and_decay_parameters():
    c=tiny('B');m=FoundationLM(c);frequency=m.inv_freq.clone()
    logs=[b.mixer.A_log.clone() for b in m.blocks if hasattr(b.mixer,'A_log')]
    m.bfloat16()
    torch.testing.assert_close(m.inv_freq,frequency,atol=0,rtol=0)
    assert m.inv_freq.dtype==torch.float32
    for i,block in enumerate([b for b in m.blocks if hasattr(b.mixer,'A_log')]):
        torch.testing.assert_close(block.mixer.A_log,logs[i],atol=0,rtol=0)
        assert block.mixer.A_log.dtype==block.mixer.dt_bias.dtype==torch.float32
