"""Recompute integer accuracies and pairing; no unsupported significance claims."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
from .data import Task,batch,oracle
from .models import FAMILIES
from .run import digest


def analyze(root):
    root=Path(root)
    for name,h in json.loads((root/'hashes.json').read_text()).items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=h:raise ValueError(f'hash mismatch: {name}')
    cfg=json.loads((root/'config.json').read_text());task=Task(**cfg['task'])
    meta=json.loads((root/'metadata.json').read_text())
    repo=Path(__file__).resolve().parents[1]
    if meta['git']['status'] or not meta['git']['commit']:raise ValueError('unfrozen run')
    if meta['config']!=cfg:raise ValueError('config mismatch')
    for name,h in {**meta['source_hashes'],meta['config_path']:meta['config_sha256']}.items():
        raw=subprocess.check_output(['git','show',f"{meta['git']['commit']}:{name}"],cwd=repo)
        if hashlib.sha256(raw).hexdigest()!=h:raise ValueError('commit/source hash mismatch')
        if hashlib.sha256((repo/name).read_bytes()).hexdigest()!=h:raise ValueError('current source changed; audit in evaluated checkout')
    expected_train=[]
    for step in range(cfg['steps']):
        x,y=batch(task,cfg['train_length'],cfg['data_seed'],'train',step*cfg['batch_size'],cfg['batch_size'])
        if any(oracle(t.tolist(),task)!=int(label) for t,label in zip(x,y)):raise ValueError('train label mismatch')
        expected_train.append(digest(x))
    records=[];failed=[]
    for seed in cfg['seeds']:
        for family in FAMILIES:
            r=json.loads((root/f'{family}_{seed}.json').read_text())
            if (r['family'],r['seed'])!=(family,seed):raise ValueError('record identity mismatch')
            if r['status']!='COMPLETE':failed.append([family,seed,r.get('error')]);continue
            if expected_train!=r['train_input_hashes']:raise ValueError('unpaired or wrong train stream')
            for series in [r['evaluation'],*r.get('inference_ablations',{}).values()]:
                if [e['length'] for e in series]!=cfg['eval_lengths']:raise ValueError('length mismatch')
                for e in series:
                    labels=[];hashes=[]
                    for start in range(0,cfg['eval_examples'],cfg['batch_size']):
                        x,_=batch(task,e['length'],cfg['data_seed'],'smoke_eval' if cfg['purpose']=='engineering_smoke' else 'qualification',start,min(cfg['batch_size'],cfg['eval_examples']-start))
                        labels.extend(oracle(t.tolist(),task) for t in x);hashes.append(digest(x))
                    if e['labels']!=labels or e['input_hashes']!=hashes:raise ValueError('evaluation data mismatch')
                    if len(e['predictions'])!=len(labels) or any(not 0<=p<task.values for p in e['predictions']):raise ValueError('invalid predictions')
                    correct=sum(a==b for a,b in zip(e['predictions'],labels))
                    if (e['correct'],e['total'],e['accuracy'])!=(correct,len(labels),correct/len(labels)):raise ValueError('metric mismatch')
            records.append(r)
    table=[]
    for family in FAMILIES:
        rows=[r for r in records if r['family']==family]
        if not rows:continue
        table.append({'family':family,'runs':len(rows),'parameters':rows[0]['parameters'],
            'mean_accuracy_by_length':{str(l):statistics.mean(next(e['accuracy'] for e in r['evaluation'] if e['length']==l) for r in rows) for l in cfg['eval_lengths']},
            'median_train_seconds':statistics.median(r['train_seconds'] for r in rows)})
    return {'audit':'PASS' if not failed else 'INCOMPLETE','complete_runs':len(records),'failed':failed,
            'chance':1/task.values,'table':table,'verdict':'Engineering evidence only; no architecture-superiority inference'}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory');args=p.parse_args()
    result=analyze(args.directory);print(json.dumps(result,indent=2))
    if result['audit']!='PASS':raise SystemExit(1)
