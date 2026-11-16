import math
import subprocess
import time
from types import SimpleNamespace
from pathlib import Path
import importlib.util
import json
import sys
import pytest
import torch
from torch.nn import functional as F
from genesis import baseline_tasks as d
from genesis import baseline_learning as b
from genesis.memory_models import MemoryLM, ModelConfig, parameter_count
from genesis.transformer import Attention, rope

torch.set_num_threads(2)


def test_query_position_loss_and_shift_rejection():
    ex=d.sample(12,'unit',0)
    labels=b.training_labels([ex],2)
    expected=[q['position'] for q in ex['queries']]
    assert torch.where(labels[0]!=-100)[0].tolist()==expected
    assert all(ex['tokens'][p-1]==2 and 3<=ex['tokens'][p]<131 for p in expected)
    logits=torch.randn(1,32,275,requires_grad=True)
    loss,_=b.query_loss(logits,[ex],2)
    target=torch.tensor([q['target'] for q in ex['queries']])
    torch.testing.assert_close(loss,F.cross_entropy(logits[0,expected],target))
    loss.backward()
    assert torch.where(logits.grad.abs().sum(-1)[0]>0)[0].tolist()==expected
    bad={**ex,'queries':[dict(q,position=q['position']-1) for q in ex['queries']]}
    with pytest.raises(AssertionError):b.training_labels([bad],2)


def test_density_changes_labels_not_input():
    ex=d.sample(12,'unit',3)
    assert (b.training_labels([ex],2)!=-100).sum()==2
    one=b.training_labels([ex],1)
    assert (one!=-100).sum()==1
    assert one[0,ex['queries'][1]['position']]==ex['queries'][1]['target']


def independent_rotation(x, offset):
    out=torch.empty_like(x)
    for t in range(x.shape[-2]):
        for i in range(x.shape[-1]//2):
            angle=(offset+t)/(10000**(2*i/x.shape[-1]))
            a,c=x[...,t,2*i],x[...,t,2*i+1]
            out[...,t,2*i]=a*math.cos(angle)-c*math.sin(angle)
            out[...,t,2*i+1]=a*math.sin(angle)+c*math.cos(angle)
    return out


def test_rope_against_scalar_trigonometry_and_relative_dot():
    torch.manual_seed(1)
    x,y=torch.randn(2,2,6,8),torch.randn(2,2,6,8)
    torch.testing.assert_close(rope(x,13),independent_rotation(x,13),atol=3e-6,rtol=3e-6)
    torch.testing.assert_close(rope(x,13).square().sum(-1),x.square().sum(-1))
    torch.testing.assert_close((rope(x,3)*rope(y,9)).sum(-1),(rope(x,6)*rope(y,12)).sum(-1),atol=5e-6,rtol=5e-6)


def test_causal_sdpa_against_explicit_attention():
    torch.manual_seed(2);att=Attention(16,2);x=torch.randn(2,7,16)
    q,k,v=att.qkv(x).reshape(2,7,3,2,8).permute(2,0,3,1,4)
    q,k=independent_rotation(q,0),independent_rotation(k,0)
    weights=(q@k.transpose(-1,-2))/math.sqrt(8)
    weights=weights.masked_fill(torch.triu(torch.ones(7,7,dtype=torch.bool),1),float('-inf')).softmax(-1)
    expected=att.out((weights@v).transpose(1,2).reshape(2,7,16))
    actual,_,_=att(x)
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)


def test_counterfactual_preserves_prefix_changes_target_and_causality():
    torch.manual_seed(42);ex=d.sample(12,'unit',4);cf=d.intervene(ex,'query')
    assert ex['tokens'][:-1]==cf['tokens'][:-1]
    assert ex['queries'][-1]['target']!=cf['queries'][-1]['target']
    model=MemoryLM(ModelConfig('transformer',width=16,layers=2,heads=2,ffn_hidden=24)).eval()
    original,_,_=model(torch.tensor([ex['tokens']]))
    changed,_,_=model(torch.tensor([cf['tokens']]))
    torch.testing.assert_close(original[:,:-1],changed[:,:-1])
    assert (original[:,-1]-changed[:,-1]).abs().max()>.001
    prefix,cache,_=model(torch.tensor([ex['tokens'][:-1]]))
    last,_,_=model(torch.tensor([[ex['tokens'][-1]]]),cache)
    torch.testing.assert_close(last[:,0],original[:,-1],atol=1e-6,rtol=1e-5)


def test_known_control_semantics():
    ex=d.encode([(3,131),(4,132)],[3,4],32,d.rng_for(1,'x',0),index=0,tag='base',active_values=4)
    assert [q['target'] for q in d.intervene(ex,'values')['queries']]==[132,131]
    assert [q['target'] for q in d.intervene(ex,'order')['queries']]==[131,132]
    over=d.intervene(ex,'overwrite')
    assert [q['target'] for q in over['queries']]==[131,133]
    assert over['queries'][-1]['overwritten']
    assert len(over['tokens'])==len(ex['tokens'])


def test_tiny_balanced_and_identical_query_prefixes():
    tiny=d.tiny_data()
    assert len(tiny)==16
    assert sorted([q['target'] for ex in tiny for q in ex['queries']])==[131]*4+[132]*4+[133]*4+[134]*4
    for a,c in zip(tiny[::2],tiny[1::2]):
        assert a['tokens'][:-1]==c['tokens'][:-1]
        assert a['queries'][0]['target']!=c['queries'][0]['target']


def test_new_binding_exclusion_and_domain_sizes():
    for k,v in [(4,4),(128,4),(4,128)]:
        for i in range(16):
            ex=d.sample(2,'unit',i,keys=k,values=v)
            for j in range(0,6,3):assert (ex['tokens'][j+1]-3)%4!=(ex['tokens'][j+2]-131)%4
    for i in range(16):
        ex=d.sample(3,'unit',i,held_binding=True)
        assert any((q['key']-3)%4==(q['target']-131)%4 for q in ex['queries'])
    with pytest.raises(ValueError):d.sample(1,'unit',0,values=1)


def test_one_factor_calibration_configs_and_disjointness():
    cfgs=d.candidate_configs();base=cfgs[0]
    assert len(cfgs)==10
    for cfg in cfgs[1:]:assert sum(cfg[k]!=base[k] for k in cfg if k!='id')==1
    train=d.pool(1,'train',dict(base,pool_size=32))
    val=d.validation(1,'validation')
    d.assert_disjoint(train,val)
    with pytest.raises(ValueError):d.assert_disjoint(train,train)


def test_sealed_design_on_unit_seed_only():
    final=d.sealed_test(999999)  # Not the actual reserved final_test_seed.
    assert len(final)==640
    for ex in final:d.check_example(ex)
    assert len({ex['sha256'] for ex in final})==640
    rows=[dict(example=ex,predictions=[q['target'] for q in ex['queries']]) for ex in final]
    score=b.metrics(rows,d.tiny_data())
    assert score['groups']['all']['correct']==1280
    assert score['query_pairs']['total']==64
    assert score['query_pairs']['both_correct']==64


def test_constant_and_key_only_cannot_pass_query_pairs():
    ex=d.sample(1,'x',0);cf=d.intervene(ex,'query')
    rows=[dict(example=e,predictions=[131]*len(e['queries'])) for e in (ex,cf)]
    assert b.metrics(rows,d.tiny_data())['query_pairs']['both_correct']==0


def test_final_access_guard_requires_commit(tmp_path,monkeypatch):
    subprocess.run(['git','init','-q',str(tmp_path)],check=True)
    monkeypatch.setattr(b,'ROOT',tmp_path)
    path=tmp_path/'selection.json';path.write_text('{}')
    with pytest.raises(ValueError):b.require_committed(path)
    subprocess.run(['git','add','selection.json'],cwd=tmp_path,check=True)
    subprocess.run(['git','-c','user.name=Unit Test','-c','user.email=unit@example.invalid','commit','-qm','fixture'],cwd=tmp_path,check=True)
    b.require_committed(path)
    path.write_text('{"changed":true}')
    with pytest.raises(ValueError):b.require_committed(path)
    with pytest.raises(ValueError):b.final_evaluate(tmp_path,{},torch.device('cpu'),time.perf_counter()+2)
    assert not (tmp_path/'final').exists()


def test_train_save_predict_micro_contract(tmp_path):
    ex=d.tiny_data()[:1]
    result,model=b.train_job(tmp_path/'job',dict(lr=.001,steps=2,supervision=1),{2:ex},ex,torch.device('cpu'),time.perf_counter()+10,tiny=True)
    assert result['status']=='COMPLETE'
    assert result['completed_steps']==2
    assert parameter_count(model)==1101888
    saved=torch.load(tmp_path/'job/model.pt',weights_only=True)
    other=MemoryLM(b.MODEL);other.load_state_dict(saved['model'])
    rows,_=b.predict(model,ex,torch.device('cpu'),time.perf_counter()+5)
    repeat,_=b.predict(other,ex,torch.device('cpu'),time.perf_counter()+5)
    assert rows==repeat


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_cuda_query_loss_backward_smoke():
    b.setup(torch.device('cuda'));model=MemoryLM(b.MODEL).cuda()
    ex=d.tiny_data()[:2];x=torch.tensor([e['tokens'] for e in ex],device='cuda')
    logits,_,_=model(x);loss,_=b.query_loss(logits,ex,1);loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def audit_module():
    spec=importlib.util.spec_from_file_location('exp002_audit',Path(__file__).resolve().parents[1]/'audit.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_failed_step_retained_without_completed_exposures(tmp_path,monkeypatch):
    def fail(*args,**kwargs):raise FloatingPointError('injected failure')
    monkeypatch.setattr(MemoryLM,'forward',fail)
    ex=d.tiny_data()[:1]
    r,_=b.train_job(tmp_path/'tiny',dict(lr=.001,steps=2,supervision=1),{2:ex},ex,torch.device('cpu'),time.perf_counter()+5,tiny=True)
    assert r['status']=='FAILED' and r['completed_steps']==0
    assert r['attempted_batch']['step']==1
    assert json.loads((tmp_path/'tiny/batch_indices.json').read_text())==[]
    assert json.loads((tmp_path/'tiny/training_counts.json').read_text())==dict(counts={},key_counts={})
    (tmp_path/'data').mkdir();b.dump(tmp_path/'data/tiny.json',d.tiny_data())
    assert audit_module().counts_from_exposures(tmp_path/'tiny',tmp_path)==dict(counts={},key_counts={})


def test_failed_tiny_and_fresh_propagate(tmp_path,monkeypatch):
    (tmp_path/'data').mkdir();b.dump(tmp_path/'data/tiny.json',d.tiny_data())
    def failed_job(out,*args,**kwargs):
        out.mkdir(parents=True,exist_ok=False)
        return dict(status='FAILED',error='injected'),None
    monkeypatch.setattr(b,'train_job',failed_job)
    with pytest.raises(RuntimeError):b.tiny_phase(tmp_path,{},torch.device('cpu'),time.perf_counter()+1)
    assert b.load(tmp_path/'tiny/phase_result.json')['status']=='FAILED'
    b.dump(tmp_path/'selection.json',dict(config=d.candidate_configs()[0]))
    monkeypatch.setattr(b,'require_committed',lambda path:None)
    monkeypatch.setattr(b,'load_banks',lambda *a,**kw:{2:d.tiny_data()})
    b.dump(tmp_path/'data/fresh_validation.json',d.tiny_data())
    with pytest.raises(RuntimeError):b.final_train(tmp_path,{},torch.device('cpu'),time.perf_counter()+1)


def test_cli_failed_phase_exits_nonzero(tmp_path,monkeypatch):
    c=tmp_path/'experiments/EXP-002';c.mkdir(parents=True)
    b.dump(c/'config.json',dict(budgets_seconds={'tiny':1}))
    monkeypatch.setattr(b,'ROOT',tmp_path)
    monkeypatch.setattr(b,'setup',lambda device:None)
    monkeypatch.setattr(b,'provenance',lambda device:{})
    monkeypatch.setattr(b,'verify_data',lambda out:None)
    def fail(*args):raise RuntimeError('injected phase failure')
    monkeypatch.setattr(b,'tiny_phase',fail)
    monkeypatch.setattr(sys,'argv',['run.py','--phase','tiny','--out',str(tmp_path),'--device','cpu'])
    with pytest.raises(SystemExit) as e:b.main()
    assert e.value.code==1
    assert b.load(tmp_path/'tiny_metadata.json')['status']=='FAILED'


@pytest.mark.parametrize('field',['in_domain_qualified','all_strata_qualified','primary_accuracy','paired_query_accuracy'])
def test_audit_rejects_tampered_final_verdict(field):
    rows=[dict(example=ex,predictions=[q['target'] for q in ex['queries']]) for ex in d.sealed_test(777777)]
    counts=dict(counts={'131':4,'132':4,'133':4,'134':4},key_counts={'3':{'131':1},'4':{'132':1}})
    a=audit_module();groups,pairs=a.recount(rows,counts)
    p=[groups[t] for t in ('primary_A2','primary_A4')]
    constant=sum(g[2] for g in p)/sum(g[1] for g in p)
    r=dict(metrics={'query_pairs':pairs},primary_accuracy=1.,primary_constant_accuracy=constant,
           paired_query_accuracy=1.,in_domain_qualified=True,all_strata_qualified=True)
    a.validate_final(rows,groups,pairs,r)
    with pytest.raises(AssertionError):a.validate_final(rows[:-1],groups,pairs,r)
    r[field]=False if isinstance(r[field],bool) else 0.
    with pytest.raises(AssertionError):a.validate_final(rows,groups,pairs,r)


def test_empty_or_all_failed_calibration_selection_auditable():
    a=audit_module()
    assert a.verify_selection([],None) is None
    assert a.verify_selection([{'status':'FAILED'}],None) is None
    with pytest.raises(AssertionError):a.verify_selection([],{'config':{}})


def test_audit_rejects_validation_example_substitution():
    a=audit_module();examples=d.tiny_data()
    rows=[dict(example=ex,predictions=[q['target'] for q in ex['queries']]) for ex in examples]
    a.validate_job_rows('tiny',rows,examples)
    changed=rows.copy();changed[0]=rows[1]
    with pytest.raises(AssertionError):a.validate_job_rows('tiny',changed,examples)
    with pytest.raises(AssertionError):a.validate_job_rows('tiny',rows[:-1],examples[:-1])


def test_tiny_control_failure_retained_and_blocks_calibration(tmp_path,monkeypatch):
    (tmp_path/'data').mkdir();b.dump(tmp_path/'data/tiny.json',d.tiny_data())
    def success(out,*a,**kw):
        out.mkdir();return dict(status='COMPLETE',tiny_gate_passed=True),None
    def fail(*args,**kwargs):raise TimeoutError('injected control timeout')
    monkeypatch.setattr(b,'train_job',success);monkeypatch.setattr(b,'predict',fail)
    with pytest.raises(TimeoutError):b.tiny_phase(tmp_path,{},torch.device('cpu'),time.perf_counter()+5)
    assert b.load(tmp_path/'tiny/phase_result.json')['controls_status']=='FAILED'
    with pytest.raises(ValueError):b.calibrate(tmp_path,{},torch.device('cpu'),time.perf_counter()+5)
