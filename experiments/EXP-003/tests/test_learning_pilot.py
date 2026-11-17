"""CPU-only invariants. No optimizer steps, GPU operations or historical edits."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import graph_design as gd
import learning_pilot as lp
import pilot_metrics as pm


def oracle_rows(data):
    return [dict(sha256=ex['sha256'],predictions=[q['target'] for q in pm.parse(ex)[1]]) for ex in data]


def test_serialized_oracle_rejects_bad_supervision():
    ex=gd.training_data(gd.constructions()[0],'train',42001)[0]
    assert pm.parse(ex)[1]
    ex['queries'][0]['target']+=1
    with pytest.raises(AssertionError):pm.parse(ex)


def test_control_pair_query_and_value_interventions():
    a,b=gd.constructions();common,_=gd.common_support(a,b)
    data=[ex for ex in gd.training_data(a,'validation',42002)
          if all((k-3,v-131) in common for k,v,_ in gd.oracle(ex)[0])]
    query,value=lp.controls(data,common)
    for source,changes in ((query,2),(value,1)):
        assert len(source)==256
        assert pm.pair_metrics(source,oracle_rows(source))['both_correct_accuracy']==1
        for first,second in zip(source[::2],source[1::2],strict=True):
            assert sum(a!=b for a,b in zip(first['tokens'],second['tokens']))==changes
            assert first['queries'][0]['target']!=second['queries'][0]['target']
    blind=[dict(sha256=ex['sha256'],predictions=[131,131]) for ex in value]
    assert pm.pair_metrics(value,blind)['both_correct']==0


def test_primary_macro_and_conditional_cluster_bounds():
    a,b=gd.constructions();suites=gd.evaluation_data(a,b,42003)
    train=[gd.training_data(s,'train',42004) for s in (a,b)]
    preds={name:oracle_rows(data) for name,data in suites.items()}
    report=pm.paired_analysis(suites,[preds,preds],train,[a.edges,b.edges])
    assert report['primary_cells']==656
    assert report['paired_difference']==0
    assert report['topology_effect']=='NOT_OBSERVED'
    assert report['model_level_interval']=='NOT ESTIMABLE'
    for arm in report['arms']:
        assert arm['primary_macro']==1
        assert arm['primary_baselines']['key_only']==0
        assert arm['primary_baselines']['support_complement']==pytest.approx(.5)
    assert report['conditional_noise_95'][0]<0<report['conditional_noise_95'][1]
    # Opposite prediction quality must produce the expected +1 macro contrast.
    wrong={name:[dict(sha256=r['sha256'],predictions=[0,0]) for r in rows] for name,rows in preds.items()}
    contrast=pm.paired_analysis(suites,[preds,wrong],train,[a.edges,b.edges])
    assert contrast['paired_difference']==1
    assert contrast['topology_effect']=='OBSERVED'


def test_macro_not_micro_when_binding_counts_differ():
    a,b=gd.constructions();suites=gd.evaluation_data(a,b,42005)
    train=[gd.training_data(s,'train',42006) for s in (a,b)]
    good={name:oracle_rows(data) for name,data in suites.items()}
    import copy
    changed=copy.deepcopy(good)
    # Exactly one of8bindings wrong; macro falls1/8, even with88cells instead80.
    for ex,row in zip(suites['lookup'],changed['lookup']):
        for j,q in enumerate(ex['queries']):
            if (q['key']-3,q['target']-131)==(1,1):row['predictions'][j]=0
    report=pm.paired_analysis(suites,[good,changed],train,[a.edges,b.edges])
    assert report['paired_difference']==pytest.approx(.125)


def test_hash_mismatch_rejected():
    data=gd.training_data(gd.constructions()[0],'train',42007)[:1]
    rows=oracle_rows(data);rows[0]['sha256']='wrong'
    with pytest.raises(AssertionError):pm.accuracy(data,rows,data)


def test_watchdog_saves_incomplete_and_probe_checkpoint(tmp_path):
    cfg=json.loads((HERE/'configs/q1_pilot_001.json').read_text())
    cfg['total_gpu_wall_cap_seconds']=12
    # Importing graph libs can take a second; four seconds ensures handler installed.
    out=tmp_path/'probe'
    lp.launch(out,tmp_path,cfg,stop_override=4,probe=True)
    assert (out/'probe_ready').exists()
    assert json.loads((out/'RESULT.json').read_text())['status']=='INCOMPLETE'
    assert json.loads((out/'WATCHDOG.json').read_text())['expired']
    assert json.loads((out/'probe_checkpoint.json').read_text())['marker']=='SAFE_CPU_PROBE_CHECKPOINT'
    with pytest.raises(FileExistsError):lp.launch(out,tmp_path,cfg,stop_override=.01,probe=True)


def test_atomic_gzip_roundtrip(tmp_path):
    path=tmp_path/'data.json.gz';value={'x':[1,2,3]}
    lp.packed(path,value)
    first=path.read_bytes()
    assert lp.loadpack(path)==value
    lp.packed(path,value)
    assert path.read_bytes()==first and not list(tmp_path.glob('*.tmp'))


def test_partial_checkpoint_preserves_state_and_step_without_training(tmp_path):
    import torch
    model=torch.nn.Linear(2,2)
    opt=torch.optim.AdamW(model.parameters())
    cfg={'model':{'test_only':'linear'},'init_seed':42}
    path=tmp_path/'partial.pt'
    recorded=lp.save_checkpoint(torch,path,model,opt,17,cfg)
    saved=torch.load(path,weights_only=True)
    assert saved['completed_steps']==17 and lp.sha(path)==recorded
    assert all(torch.equal(t,saved['model'][k]) for k,t in model.state_dict().items())
    assert saved['optimizer']==opt.state_dict()
    assert not list(tmp_path.glob('*.tmp'))
