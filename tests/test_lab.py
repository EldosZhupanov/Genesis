import json
from pathlib import Path
import pytest
import torch
from genesis_lab.data import Task, batch, oracle, sample
from genesis_lab.models import FAMILIES, AttentionBlock, RecallModel, match_widths, parameter_count

torch.set_num_threads(2)


def model(family):
    torch.manual_seed(19)
    t=Task(keys=4,values=4,noise=4,pairs=2)
    return t,RecallModel(family,t.vocab,t.values,width=16,layers=2,window=4)


def test_generator_oracle_splits_and_hidden_label():
    task=Task()
    for length in [128,256,512,1024,2048]:
        for i in range(30):
            x,y=sample(task,length,44,'train',i)
            assert len(x)==length and oracle(x,task)==y
            assert x[-2]==1 and 2<=x[-1]<task.value_start
            assert all(task.noise_start<=z<task.vocab for z in x[3*task.pairs:-2])
            assert x==sample(task,length,44,'train',i)[0]
            assert x!=sample(task,length,44,'qualification',i)[0]
    # Fresh assignments: a fixed key does not always have the same value.
    observed={}
    for i in range(100):
        x,y=sample(task,32,44,'train',i);observed.setdefault(x[-1],set()).add(y)
    assert all(len(v)>1 for v in observed.values())


def test_oracle_rejects_label_leak_and_handles_overwrite():
    t=Task(keys=4,values=4,noise=4,pairs=2)
    tokens=[0,2,t.value_start,0,2,t.value_start+1,1,2]
    assert oracle(tokens,t)==1
    with pytest.raises(ValueError):oracle(tokens+[t.value_start+1],t)
    with pytest.raises(ValueError):sample(t,7,1,'test',0)


@pytest.mark.parametrize('family',FAMILIES)
def test_causality_state_reset_and_gradients(family):
    task,m=model(family);m.eval()
    x,y=batch(task,16,11,'test',0,3)
    changed=x.clone();changed[:,8:]=task.noise_start
    with torch.no_grad():
        prefix=m.encode(x)[:,:8];other=m.encode(changed)[:,:8]
        assert torch.allclose(prefix,other,atol=2e-5,rtol=2e-5)
        expected=m(x);m(changed);actual=m(x)
        assert torch.equal(expected,actual)
        assert torch.allclose(expected.flip(0),m(x.flip(0)),atol=2e-5,rtol=2e-5)
    loss=torch.nn.functional.cross_entropy(m(x),y);loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    if family=='hgm':
        assert all(b.gate.weight.grad.abs().sum()>0 for b in m.blocks)
        assert all(b.memory.cell.weight_hh_l0.grad.abs().sum()>0 for b in m.blocks)
        assert all(b.attention.qkv.weight.grad.abs().sum()>0 for b in m.blocks)
    if family=='selective_ssm':
        assert all(b.log_rate.grad.abs().sum()>0 for b in m.blocks)


def test_local_attention_excludes_remote_and_future_tokens():
    torch.manual_seed(7);layer=AttentionBlock(16,4,window=4)
    x=torch.randn(2,12,16);modified=x.clone();modified[:,:8]+=20
    assert torch.allclose(layer(x)[:,11],layer(modified)[:,11],atol=1e-5,rtol=1e-5)


@pytest.mark.parametrize('family',FAMILIES)
def test_small_batch_can_be_fitted(family):
    # Optimization sanity only; memorizing four fixed examples is not recall generalization.
    task,m=model(family);x,y=batch(task,16,73,'overfit',0,4)
    opt=torch.optim.AdamW(m.parameters(),lr=0.01,weight_decay=0)
    initial=torch.nn.functional.cross_entropy(m(x),y).item()
    for _ in range(120):
        opt.zero_grad();loss=torch.nn.functional.cross_entropy(m(x),y);loss.backward();opt.step()
    final=torch.nn.functional.cross_entropy(m(x),y).item()
    assert final<initial*0.15 and (m(x).argmax(-1)==y).all(), (family,initial,final)


def test_parameter_matching_has_no_dummy_parameters():
    for filename in ['smoke.json','pilot_draft.json']:
        cfg=json.loads((Path(__file__).parents[1]/'configs'/filename).read_text());task=Task(**cfg['task'])
        widths=match_widths(task,cfg['target_parameters'],cfg['layers'],window=cfg['window'])
        assert max(v['relative_error'] for v in widths.values())<=cfg['parameter_tolerance']
        for family,info in widths.items():
            with torch.device('meta'):
                m=RecallModel(family,task.vocab,task.values,info['width'],cfg['layers'],window=cfg['window'])
            assert parameter_count(m)==info['parameters']


def test_hgm_fixed_gate_ablation_changes_function():
    task,m=model('hgm');x,_=batch(task,16,13,'test',0,2)
    baseline=m(x)
    for mode in ['fixed_half','attention_only','memory_only']:
        m.ablation=mode
        assert not torch.allclose(m(x),baseline)


def test_invalid_model_config():
    with pytest.raises(ValueError):RecallModel('mamba2',32,4)
    with pytest.raises(ValueError):RecallModel('hgm',32,4,width=17)


def test_length_changes_only_distractor_count():
    t=Task()
    for i in range(20):
        short,y=sample(t,128,77,'test',i)
        for length in [256,512,1024,2048]:
            long,z=sample(t,length,77,'test',i)
            assert short[:-2]==long[:126]
            assert short[-2:]==long[-2:] and y==z


def test_runner_rejects_unfrozen_source_before_creating_output(tmp_path,monkeypatch):
    import sys
    from genesis_lab import run
    cfg=Path(__file__).parents[1]/'configs'/'smoke.json'
    out=tmp_path/'must_not_exist'
    monkeypatch.setattr(sys,'argv',['run','--config',str(cfg),'--out',str(out),'--device','cpu'])
    for provenance in [{'commit':None,'status':None},{'commit':'abc','status':' M source.py'}]:
        monkeypatch.setattr(run,'git_info',lambda _:provenance)
        with pytest.raises(RuntimeError,match='clean Git tree'):run.main()
        assert not out.exists()


def test_audit_rejects_corrupted_artifact(tmp_path):
    import hashlib
    from genesis_lab.analyze import analyze
    (tmp_path/'hashes.json').write_text(json.dumps({'record.json':hashlib.sha256(b'original').hexdigest()}))
    (tmp_path/'record.json').write_text('modified')
    with pytest.raises(ValueError,match='hash mismatch'):analyze(tmp_path)


def test_audit_rejects_unfrozen_run(tmp_path):
    from genesis_lab.analyze import analyze
    (tmp_path/'hashes.json').write_text('{}')
    cfg=json.loads((Path(__file__).parents[1]/'configs'/'smoke.json').read_text())
    (tmp_path/'config.json').write_text(json.dumps(cfg))
    (tmp_path/'metadata.json').write_text(json.dumps({'git':{'commit':None,'status':None}}))
    with pytest.raises(ValueError,match='unfrozen run'):analyze(tmp_path)
