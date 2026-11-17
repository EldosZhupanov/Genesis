"""Independent CPU-only audit of the frozen Q1 pilot. Never trains a model."""
import argparse
from collections import Counter,defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    path=Path(path)
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix=='.gz' else path.read_text())


def answers(ex):
    # Independent from graph_design.oracle and pilot_metrics.parse.
    memory={};qs=[]
    for p,token in enumerate(ex['tokens']):
        if token==1:memory[ex['tokens'][p+1]]=ex['tokens'][p+2]
        if token==2:
            key=ex['tokens'][p+1]
            qs.append((p+1,key,memory[key]))
    assert qs==[(q['position'],q['key'],q['target']) for q in ex['queries']]
    encoded=json.dumps(ex['tokens'],sort_keys=True,separators=(',',':')).encode()
    assert hashlib.sha256(encoded).hexdigest()==ex['sha256']
    return memory,qs


def counts(data,rows):
    assert len(data)==len(rows)
    correct=total=0
    for ex,row in zip(data,rows,strict=True):
        assert ex['sha256']==row['sha256']
        qs=answers(ex)[1]
        assert len(qs)==len(row['predictions'])
        correct+=sum(pred==q[2] for pred,q in zip(row['predictions'],qs))
        total+=len(qs)
    return dict(correct=correct,total=total)


def paired(data,rows):
    groups=defaultdict(list)
    for ex,row in zip(data,rows,strict=True):
        qs=answers(ex)[1]
        j=next(i for i,q in enumerate(qs) if q[1]==ex['focus_key']) if 'focus_key' in ex else 0
        groups[ex['pair_id']].append((row['predictions'][j],qs[j][2]))
    assert all(len(v)==2 and v[0][1]!=v[1][1] for v in groups.values())
    return dict(pairs=len(groups),both_correct=sum(all(p==y for p,y in group) for group in groups.values()))


def audit(data_dir,run,out):
    start=time.monotonic()
    if out.exists():raise FileExistsError(out)
    seal=load(data_dir/'seal.json');meta=load(run/'metadata.json')
    assert sha(data_dir/'development.json.gz')==seal['development_sha256']
    assert sha(data_dir/'sealed_final.json.gz')==seal['final_sha256']
    protected=load(ROOT/'experiments/EXP-003/PILOT_PROTECTED.json')['sha256']
    assert all(sha(ROOT/p)==h for p,h in protected.items())
    assert all(sha(ROOT/p)==h for p,h in meta['sources'].items())
    bundle=load(data_dir/'development.json.gz');suites=load(data_dir/'sealed_final.json.gz')
    raw=[load(run/f'final_predictions_{i}.json.gz') for i in range(2)]
    qpred=load(run/'qualification_predictions.json.gz')
    qr=load(run/'qualification.json');result=load(run/'RESULT.json');analysis=load(run/'analysis.json')
    assert result['status']=='COMPLETED' and result['steps']==[900,900]
    assert sha(run/'qualification.pt')==qr['checkpoint_sha256']
    assert sha(run/'initialization.pt')==result['initialization_sha256']
    qualification={name:counts(bundle[key],qpred[name]) for name,key in
                   [('train','qualification_train'),('validation','qualification_validation'),('query_control','query_control'),('value_control','value_control')]}
    for name in ('train','validation'):
        assert all(qualification[name][k]==qr[name][k] for k in ('correct','total'))
    for name in ('query_control','value_control'):
        qualification[name]['pair']=paired(bundle[name],qpred[name])
        assert qualification[name]['pair']['both_correct']==qr[name]['both_correct']
    edges=[set(map(tuple,e)) for e in bundle['specs']]
    common=edges[0]&edges[1];held={(k,v) for k in range(5) for v in range(5)}-edges[0]-edges[1]
    per=[defaultdict(lambda:[0,0]),defaultdict(lambda:[0,0])];cells=[]
    for i,ex in enumerate(suites['lookup']):
        memory,qs=answers(ex)
        for j,(_,key,target) in enumerate(qs):
            edge=key-3,target-131
            if edge in held and all((k-3,v-131) in common for k,v in memory.items() if k!=key):
                cells.append((i,edge))
                for arm in range(2):
                    per[arm][edge][0]+=raw[arm]['lookup'][i]['predictions'][j]==target
                    per[arm][edge][1]+=1
    assert len(held)==8 and all(set(arm)==held for arm in per)
    macro=[sum(c/n for c,n in arm.values())/8 for arm in per]
    for i,m in enumerate(macro):assert abs(m-analysis['arms'][i]['primary_macro'])<1e-12
    multiplicity=Counter(edge for _,edge in cells);masses=Counter()
    for i,edge in cells:masses[i]+=1/(8*multiplicity[edge])
    eps=math.sqrt(2*math.log(2/.05)*sum(w*w for w in masses.values()))
    gap=macro[0]-macro[1];interval=[max(-1,gap-eps),min(1,gap+eps)]
    assert abs(gap-analysis['paired_difference'])<1e-12
    assert all(abs(x-y)<1e-12 for x,y in zip(interval,analysis['conditional_noise_95']))
    suite_counts=[{name:counts(data,raw[arm][name]) for name,data in suites.items()} for arm in range(2)]
    cf=[paired(suites['unseen_counterfactual'],raw[i]['unseen_counterfactual']) for i in range(2)]
    for i in range(2):
        assert suite_counts[i]['lookup']['correct']==analysis['arms'][i]['lookup']['correct']
        assert cf[i]['both_correct']==analysis['arms'][i]['counterfactual']['both_correct']
        for name in ('overwrite_seen','overwrite_unseen'):
            assert suite_counts[i][name]['correct']==analysis['arms'][i]['overwrite'][name]['correct']
    # CPU inference only, no optimizer import/creation or .cuda().
    import torch
    from genesis.memory_models import MemoryLM,ModelConfig,parameter_count
    torch.set_num_threads(2)
    frozen=load(run/'checkpoint_freeze.json')
    out.mkdir(parents=True)
    mismatches=[]
    for arm in range(2):
        checkpoint=run/f'arm_{arm}.pt'
        assert sha(checkpoint)==frozen['checkpoint_sha256'][arm]
        ckpt=torch.load(checkpoint,map_location='cpu',weights_only=True)
        assert ckpt['completed_steps']==900
        model=MemoryLM(ModelConfig(**ckpt['model_config']));model.load_state_dict(ckpt['model']);model.eval()
        assert parameter_count(model)==1101888
        pred={};bad=0;num=0
        with torch.inference_mode():
            for name,data in suites.items():
                rows=[]
                for offset in range(0,len(data),64):
                    batch=data[offset:offset+64]
                    logits,_,_=model(torch.tensor([ex['tokens'] for ex in batch]))
                    for j,ex in enumerate(batch):
                        positions=[p for p,_,_ in answers(ex)[1]]
                        ps=logits[j,positions].argmax(-1).tolist()
                        expected=raw[arm][name][offset+j]['predictions']
                        bad+=sum(p!=q for p,q in zip(ps,expected,strict=True));num+=len(ps)
                        rows.append(dict(sha256=ex['sha256'],predictions=ps))
                pred[name]=rows
        (out/f'cpu_predictions_{arm}.json.gz').write_bytes(gzip.compress(json.dumps(pred,sort_keys=True).encode(),mtime=0))
        mismatches.append(dict(arm=arm,queries=num,argmax_mismatches=bad))
        assert bad==0,'CPU inference differs from stored GPU predictions'
    report=dict(status='PASS',protected_files=len(protected),source_hashes='PASS',qualification=qualification,
                primary_macro=macro,paired_difference=gap,conditional_noise_95=interval,primary_cells=len(cells),
                suite_counts=suite_counts,counterfactual=cf,cpu_replay=mismatches,
                cpu_seconds=time.monotonic()-start,pytorch=str(torch.__version__),script_sha256=sha(__file__),command=sys.argv,
                neural_training=False,gpu_work=False)
    (out/'AUDIT.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();audit(args.data,args.run,args.output)
