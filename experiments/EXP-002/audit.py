"""Independent serialized-grammar/count audit; optional CPU checkpoint replay."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def parse(ex):
    tokens=ex['tokens'];state={};last={};count=Counter();answers=[];i=0
    assert len(tokens)==ex['length']
    assert hashlib.sha256(json.dumps(tokens,separators=(',',':')).encode()).hexdigest()==ex['sha256']
    while i<len(tokens):
        if tokens[i]==1:
            k,v=tokens[i+1:i+3]
            assert 3<=k<131 and 131<=v<259
            state[k]=v;last[k]=i+2;count[k]+=1;i+=3
        elif tokens[i]==2:
            k=tokens[i+1];answers.append((i+1,k,state[k],i+1-last[k],count[k]>1));i+=2
        else:
            assert 259<=tokens[i]<275;i+=1
    assert len(answers)==len(ex['queries'])
    for got,q in zip(answers,ex['queries']):
        assert got==(q['position'],q['key'],q['target'],q['distance'],q['overwritten'])
    return answers


def recount(rows, counts):
    f={int(k):v for k,v in counts['counts'].items()};constant=min(f,key=lambda v:(-f[v],v))
    keyonly={int(k):min(map(int,c),key=lambda v:(-c[str(v)],v)) for k,c in counts['key_counts'].items()}
    totals=defaultdict(lambda:[0,0,0,0]);by_hash={r['example']['sha256']:r for r in rows}
    pairs=[]
    for row in rows:
        ex=row['example'];qs=parse(ex)
        for prediction,(_,k,v,_,_) in zip(row['predictions'],qs,strict=True):
            for tag in ('all',ex['tag']):
                g=totals[tag];g[0]+=prediction==v;g[1]+=1;g[2]+=constant==v;g[3]+=keyonly.get(k,constant)==v
        if ex['tag']=='query' and ex.get('parent_hash') in by_hash:
            p=by_hash[ex['parent_hash']]
            assert ex['tokens'][:-1]==p['example']['tokens'][:-1]
            assert qs[-1][2]!=parse(p['example'])[-1][2]
            pairs.append(p['predictions'][-1]==parse(p['example'])[-1][2] and row['predictions'][-1]==qs[-1][2])
    return dict(totals),dict(total=len(pairs),both_correct=sum(pairs))


def counts_from_exposures(job, campaign):
    cfg=read(job/'result.json')['config'];label_counts=Counter();key_counts=defaultdict(Counter)
    if job.name in ('tiny','tiny_single_example'):
        examples=read(campaign/'data/tiny.json');examples=examples[:1] if job.name.endswith('example') else examples
        banks={2:examples}
    else:
        stage='fresh' if job.name=='fresh' else 'calibration'
        banks={a:read(campaign/'data'/stage/f"k{cfg['keys']}_v{cfg['values']}_l{cfg['length']}_a{a}.json")[:cfg['pool_size']]
               for a in ((2,4) if cfg['curriculum'] else (2,))}
    parsed={a:[parse(ex) for ex in rows] for a,rows in banks.items()}
    indices=read(job/'batch_indices.json');history=read(job/'history.json')
    assert len(indices)==len(history)==read(job/'result.json')['completed_steps']
    for batch,h in zip(indices,history):
        labels=0;tokens=0
        for j in batch['indices']:
            ex=banks[batch['associations']][j];qs=parsed[batch['associations']][j]
            selected=qs if cfg['supervision']>=len(qs) else [qs[ex['index']%len(qs)]]
            for _,k,v,_,_ in selected:
                label_counts[v]+=1;key_counts[k][v]+=1;labels+=1
            tokens+=ex['length']
        assert h['supervised_queries']==labels and h['tokens']==tokens
    actual=dict(counts={str(k):v for k,v in label_counts.items()},key_counts={str(k):{str(v):n for v,n in c.items()} for k,c in key_counts.items()})
    assert actual==read(job/'training_counts.json')
    return actual


def replay(rows, checkpoint):
    sys.path.insert(0,str(ROOT/'src'))
    import torch
    from genesis.memory_models import MemoryLM,ModelConfig
    torch.set_num_threads(2)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model=MemoryLM(ModelConfig(**saved['model_config'])).eval();model.load_state_dict(saved['model'])
    done=0
    with torch.inference_mode():
        for start in range(0,len(rows),32):
            group=rows[start:start+32]
            assert len({r['example']['length'] for r in group})==1
            logits,_,_=model(torch.tensor([r['example']['tokens'] for r in group]))
            for i,row in enumerate(group):
                positions=[q['position'] for q in row['example']['queries']]
                assert logits[i,positions].argmax(-1).tolist()==row['predictions']
                done+=len(positions)
    return done


def audit(campaign,stage,replay_cpu=False):
    protected=read(ROOT/'experiments/EXP-002/PROTECTED.json')['sha256']
    for name,h in protected.items():assert sha(ROOT/name)==h,name
    assert (campaign/'prepare_metadata.json').exists()
    for path in campaign.glob('*metadata.json'):
        assert read(path)['source_sha256']
        for name,h in read(path)['source_sha256'].items():assert sha(ROOT/name)==h,name
    hashes=set();datasets=[]
    for name,h in read(campaign/'data_manifest.json').items():
        assert sha(campaign/name)==h
        rows=read(campaign/name);local=set()
        for ex in rows:parse(ex);assert ex['sha256'] not in hashes;assert ex['sha256'] not in local;local.add(ex['sha256'])
        hashes.update(local);datasets+=rows
    summary=dict(audit='PASS',protected_files=len(protected),development_examples_checked=len(datasets),jobs={})
    jobs=[campaign/'tiny']
    if (campaign/'tiny_single_example/result.json').exists():jobs.append(campaign/'tiny_single_example')
    if stage in ('calibration','final'):jobs+=sorted(p.parent for p in (campaign/'calibration').glob('*/result.json'))
    if stage=='final' and (campaign/'fresh/result.json').exists():jobs+=[campaign/'fresh']
    for job in jobs:
        r=read(job/'result.json');counts=counts_from_exposures(job,campaign)
        if r['status']!='COMPLETE':summary['jobs'][job.name]={'status':r['status']};continue
        assert sha(job/'model.pt')==r['checkpoint_sha256']
        rows=read(job/'predictions.json');groups,pairs=recount(rows,counts)
        if job.name in ('tiny','tiny_single_example'):
            expected=read(campaign/'data/tiny.json')[:1 if job.name.endswith('example') else 16]
        else:
            expected=read(campaign/'data'/('fresh_validation.json' if job.name=='fresh' else 'calibration_validation.json'))
        validate_job_rows(job.name,rows,expected)
        if job.name=='tiny':assert pairs['total']==8
        for tag,g in groups.items():
            reported=r['metrics']['groups'][tag]
            assert g==[reported['correct'],reported['total'],reported['constant_correct'],reported['key_only_correct']]
        summary['jobs'][job.name]=dict(status='COMPLETE',correct=groups['all'][0],total=groups['all'][1],steps=r['completed_steps'])
    tiny=read(campaign/'tiny/phase_result.json')
    tiny_ok=summary['jobs']['tiny']['status']=='COMPLETE' and summary['jobs']['tiny']['correct']/16>=.99
    assert tiny.get('tiny_gate_passed',False)==tiny_ok
    summary['tiny_gate_passed']=tiny_ok
    if stage in ('calibration','final'):
        progress=read(campaign/'calibration/progress.json') if (campaign/'calibration/progress.json').exists() else []
        for record in progress:
            assert record==read(campaign/'calibration'/record['config']['id']/'result.json')
        eligible=[(i,r) for i,r in enumerate(progress) if r['status']=='COMPLETE']
        selected=read(campaign/'selection.json') if (campaign/'selection.json').exists() else None
        best=verify_selection(progress,selected)
        summary['selection']='VERIFIED' if best is not None else 'NO_COMPLETE_ARMS'
    if stage=='final':
        if not (campaign/'final/result.json').exists():
            summary['final']=dict(status='NOT_RUN_OR_FAILED',seal_not_opened_by_audit=True)
            return summary
        assert sha(campaign/'sealed_final.json')==read(campaign/'seal.json')['sha256']
        final=read(campaign/'sealed_final.json')
        for ex in final:parse(ex);assert ex['sha256'] not in hashes
        rows=read(campaign/'final/predictions.json');assert [r['example'] for r in rows]==final
        counts=read(campaign/'fresh/training_counts.json');groups,pairs=recount(rows,counts)
        result=read(campaign/'final/result.json')
        for tag,g in groups.items():
            r=result['metrics']['groups'][tag];assert g==[r['correct'],r['total'],r['constant_correct'],r['key_only_correct']]
        validate_final(rows,groups,pairs,result)
        summary['final']=dict(groups=groups,query_pairs=pairs,examples=len(final))
        if replay_cpu:summary['cpu_replayed_predictions']=replay(rows,campaign/'fresh/model.pt')
    return summary


def validate_job_rows(name,rows,expected):
    assert [r['example'] for r in rows]==expected
    if name=='tiny':n,q=16,16
    elif name=='tiny_single_example':n,q=1,1
    else:n,q=128,256
    assert len(rows)==n and sum(len(r['predictions']) for r in rows)==q


def validate_final(rows,groups,pairs,result):
    required={'primary_A2','primary_A4','query','values','order','overwrite','new_bindings','long','keys128','values128'}
    tags=Counter(r['example']['tag'] for r in rows)
    assert set(tags)==required and all(n==64 for n in tags.values())
    assert len(rows)==640 and groups['all'][1]==1280
    for row in rows:
        ex=row['example'];tag=ex['tag']
        assert len(ex['queries'])==2
        assert ex['length']==(64 if tag=='long' else 32)
        assert ex['active_keys']==(128 if tag=='keys128' else 4)
        assert ex['active_values']==(128 if tag=='values128' else 4)
        if tag=='primary_A2':assert ex['associations']==2
        if tag=='primary_A4':assert ex['associations']==4
        if tag=='new_bindings':assert any((q['key']-3)%4==(q['target']-131)%4 for q in ex['queries'])
    assert pairs['total']==64 and pairs['both_correct']==result['metrics']['query_pairs']['both_correct']
    p=[groups[t] for t in ('primary_A2','primary_A4')]
    primary=sum(g[0] for g in p)/sum(g[1] for g in p)
    constant=sum(g[2] for g in p)/sum(g[1] for g in p)
    pair=pairs['both_correct']/pairs['total']
    qualified=primary>=.9 and pair>=.9 and primary-constant>=.5
    robust=qualified and all(g[0]/g[1]>=.9 for tag,g in groups.items() if tag!='all')
    assert result['primary_accuracy']==primary and result['primary_constant_accuracy']==constant
    assert result['paired_query_accuracy']==pair and result['in_domain_qualified']==qualified
    assert result['all_strata_qualified']==robust


def verify_selection(progress,selected):
    eligible=[(i,r) for i,r in enumerate(progress) if r['status']=='COMPLETE']
    if not eligible:
        assert selected is None
        return None
    _,best=max(eligible,key=lambda z:(z[1]['metrics']['groups']['all']['accuracy'],-z[0]))
    assert selected is not None and selected['config']==best['config']
    return best


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('campaign');p.add_argument('--stage',choices=['tiny','calibration','final'],required=True);p.add_argument('--replay-cpu',action='store_true')
    args=p.parse_args();start=time.perf_counter()
    result=audit(Path(args.campaign),args.stage,args.replay_cpu);result['seconds']=time.perf_counter()-start
    print(json.dumps(result,indent=2))
