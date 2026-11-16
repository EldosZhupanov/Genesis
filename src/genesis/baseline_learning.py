"""EXP-002: bounded Transformer-only qualification, separate from frozen EXP-001."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time
import traceback

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from torch.nn import functional as F
from . import baseline_tasks as data
from .memory_models import MemoryLM, ModelConfig, parameter_count
from .memory_experiment import dump, synchronize, memory, reset_peak

ROOT = Path(__file__).resolve().parents[2]
MODEL = ModelConfig('transformer', vocab_size=275, width=192, layers=2, heads=4, ffn_hidden=608)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def setup(device):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(42)


def provenance(device):
    files = sorted((ROOT/'src/genesis').glob('*.py')) + sorted((ROOT/'experiments/EXP-002').glob('*.py'))
    files += sorted((ROOT/'experiments/EXP-002/tests').glob('*.py'))
    files += [ROOT/'experiments/EXP-002/PROTOCOL.md', ROOT/'experiments/EXP-002/config.json',
              ROOT/'experiments/EXP-002/PROTECTED.json']
    for path in files:
        committed = subprocess.run(['git','show',f'HEAD:{path.relative_to(ROOT)}'],cwd=ROOT,capture_output=True)
        if committed.returncode or committed.stdout != path.read_bytes():
            raise ValueError(f'Unfrozen source/config: {path}')
    for name, expected in load(ROOT/'experiments/EXP-002/PROTECTED.json')['sha256'].items():
        if sha(ROOT/name) != expected: raise ValueError(f'Protected EXP-001 changed: {name}')
    result = dict(git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                  source_sha256={str(p.relative_to(ROOT)):sha(p) for p in files},
                  python=__import__('platform').python_version(), pytorch=str(torch.__version__),
                  platform=__import__('platform').platform(), cpu=__import__('platform').processor(),
                  cpu_threads=torch.get_num_threads(),
                  cuda_runtime=torch.version.cuda, model=asdict(MODEL), init_seed=42,
                  deterministic=True, tf32=False, device=str(device))
    if device.type == 'cuda':
        p=torch.cuda.get_device_properties(device)
        result.update(gpu=p.name,vram_bytes=p.total_memory,free_total=list(torch.cuda.mem_get_info()))
        result['driver']=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip()
    return result


def bank_name(cfg, associations):
    return f"k{cfg['keys']}_v{cfg['values']}_l{cfg['length']}_a{associations}.json"


def prepare(out, config):
    out.mkdir(parents=True,exist_ok=False)
    d=out/'data';d.mkdir()
    collections=[]
    for stage, seed in [('calibration',config['calibration_data_seed']),('fresh',config['fresh_data_seed'])]:
        directory=d/stage;directory.mkdir()
        banks={}
        for cfg in data.candidate_configs():
            for a in ((2,4) if cfg['curriculum'] else (2,)):
                name=bank_name(cfg,a)
                if name not in banks:
                    banks[name]=data.pool(seed,stage+'_train',dict(cfg,pool_size=1024),a)
                    dump(directory/name,banks[name]);collections.append(banks[name])
        validation=data.validation(seed,stage+'_validation')
        dump(d/(stage+'_validation.json'),validation);collections.append(validation)
    tiny=data.tiny_data(config['tiny_data_seed']);dump(d/'tiny.json',tiny);collections.append(tiny)
    final=data.sealed_test(config['final_test_seed'])
    data.assert_disjoint(*collections,final)
    # Procedural seal: mechanical generation/checks only; no model evaluation.
    dump(out/'sealed_final.json',final)
    dump(out/'seal.json',dict(sha256=sha(out/'sealed_final.json'),examples=len(final),
                            status='SEALED_NO_MODEL_EVALUATION',type='procedural, not access-control cryptography'))
    dump(out/'data_manifest.json',{str(p.relative_to(out)):sha(p) for p in sorted(d.rglob('*.json'))})


def training_labels(examples, supervision):
    labels=[]
    for ex in examples:
        data.check_example(ex)
        row=[-100]*len(ex['tokens'])
        qs=ex['queries']
        selected=qs if supervision >= len(qs) else [qs[ex['index'] % len(qs)]]
        for q in selected:row[q['position']]=q['target']
        labels.append(row)
    return torch.tensor(labels)


def query_loss(logits, examples, supervision):
    labels=training_labels(examples,supervision).to(logits.device)
    return F.cross_entropy(logits.flatten(0,1),labels.flatten()),labels


@torch.inference_mode()
def predict(model, examples, device, deadline):
    model.eval(); rows=[]; reset_peak(device);synchronize(device);start=time.perf_counter()
    # Batch only equal lengths, preserving sample order.
    for offset in range(0,len(examples),32):
        batch=examples[offset:offset+32]
        if time.perf_counter() >= deadline:raise TimeoutError('Evaluation deadline')
        if len({ex['length'] for ex in batch})>1:
            for ex in batch:
                part,_=predict(model,[ex],device,deadline);rows.extend(part)
            continue
        x=torch.tensor([ex['tokens'] for ex in batch],device=device)
        logits,_,_=model(x)
        if not torch.isfinite(logits).all():raise FloatingPointError('Nonfinite eval logits')
        for i,ex in enumerate(batch):
            positions=[q['position'] for q in ex['queries']]
            rows.append(dict(example=ex,predictions=logits[i,positions].argmax(-1).cpu().tolist()))
    synchronize(device)
    return rows,dict(seconds=time.perf_counter()-start,memory=memory(device))


def metrics(rows, training):
    if isinstance(training,dict):
        freq=Counter({int(k):v for k,v in training['counts'].items()})
        perkey={int(k):Counter({int(v):n for v,n in counts.items()}) for k,counts in training['key_counts'].items()}
    else:
        freq=Counter(q['target'] for ex in training for q in ex['queries'])
        perkey=defaultdict(Counter)
        for ex in training:
            for q in ex['queries']:perkey[q['key']][q['target']]+=1
    constant=min(freq,key=lambda x:(-freq[x],x))
    keymajor={k:min(c,key=lambda v:(-c[v],v)) for k,c in perkey.items()}
    groups=defaultdict(lambda:dict(correct=0,total=0,constant_correct=0,key_only_correct=0,random_expected_correct=0.0,sequence_correct=0,sequences=0))
    for row in rows:
        ex=row['example']; qs=data.check_example(ex);matches=[]
        for pred,q in zip(row['predictions'],qs,strict=True):
            ok=int(pred==q['target']);matches.append(ok)
            for tag in ('all',ex['tag']):
                g=groups[tag];g['correct']+=ok;g['total']+=1
                g['constant_correct']+=constant==q['target']
                g['key_only_correct']+=keymajor.get(q['key'],constant)==q['target']
                g['random_expected_correct']+=1/ex['active_values']
        for tag in ('all',ex['tag']):
            groups[tag]['sequence_correct']+=all(matches);groups[tag]['sequences']+=1
    for g in groups.values():
        g.update(accuracy=g['correct']/g['total'],dictionary_correct=g['total'])
    by_hash={r['example']['sha256']:r for r in rows}
    pairs=[]
    for row in rows:
        ex=row['example']
        if ex['tag']=='query' and ex.get('parent_hash') in by_hash:
            orig=by_hash[ex['parent_hash']]
            assert orig['example']['tokens'][:-1]==ex['tokens'][:-1]
            a,b=orig['example']['queries'][-1]['target'],ex['queries'][-1]['target']
            assert a!=b
            pairs.append(dict(parent_hash=ex['parent_hash'],both_correct=orig['predictions'][-1]==a and row['predictions'][-1]==b,
                              prediction_changed=orig['predictions'][-1]!=row['predictions'][-1]))
    return dict(groups=dict(groups),constant_value=constant,
                query_pairs=dict(total=len(pairs),both_correct=sum(p['both_correct'] for p in pairs),
                                 prediction_changed=sum(p['prediction_changed'] for p in pairs)),pair_rows=pairs)


def train_job(out, cfg, banks, validation, device, deadline, *, tiny=False):
    job_start=time.perf_counter()
    out.mkdir(parents=True,exist_ok=False)
    model=None;optimizer=None
    history=[];seconds=0.;peaks=[];indices=[];rng=random.Random(314159)
    counts=Counter();key_counts=defaultdict(Counter)
    passed=False;attempted_batch=None
    try:
        setup(device)
        if device.type=='cuda':torch.cuda.empty_cache()
        model=MemoryLM(MODEL).to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=.01)
        reset_peak(device);synchronize(device);start=time.perf_counter()
        for step in range(cfg['steps']):
            if time.perf_counter()>=deadline:raise TimeoutError('Training deadline')
            a=4 if cfg.get('curriculum') and step>=cfg['steps']//2 else 2
            bank=banks[a]
            selected=list(range(len(bank))) if tiny else [rng.randrange(len(bank)) for _ in range(16)]
            attempted_batch=dict(step=step+1,associations=a,indices=selected)
            examples=[bank[i] for i in selected]
            model.train();optimizer.zero_grad(set_to_none=True)
            x=torch.tensor([ex['tokens'] for ex in examples],device=device)
            logits,_,_=model(x)
            loss,labels=query_loss(logits,examples,cfg['supervision'])
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite train loss')
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            item=dict(step=step+1,loss=float(loss.detach().cpu()),gradient_norm=float(norm.cpu()),
                      train_batch_accuracy=float((logits.argmax(-1)[labels!=-100]==labels[labels!=-100]).float().mean().cpu()),
                      supervised_queries=int((labels!=-100).sum()),tokens=x.numel())
            history.append(item)
            indices.append(dict(associations=a,indices=selected))
            for ex in examples:
                qs=ex['queries']
                selected_q=qs if cfg['supervision']>=len(qs) else [qs[ex['index']%len(qs)]]
                for q in selected_q:
                    counts[q['target']]+=1;key_counts[q['key']][q['target']]+=1
            if device.type=='cuda' and torch.cuda.max_memory_allocated()>2*1024**3:
                raise MemoryError('2GiB allocated cap exceeded')
            del logits,loss
            interval=20 if tiny else 200
            if (step+1)%interval==0 or step+1==cfg['steps']:
                synchronize(device);seconds+=time.perf_counter()-start;peaks.append(memory(device))
                rows,timing=predict(model,validation,device,deadline)
                score=metrics(rows,dict(counts=counts,key_counts=key_counts))
                item['validation']=dict(accuracy=score['groups']['all']['accuracy'],measurement=timing)
                dump(out/'history.json',history)
                if tiny:
                    # tiny_data has both query variants adjacent; all16 correct required.
                    passed=score['groups']['all']['accuracy']>=.99
                    if passed:break
                reset_peak(device);synchronize(device);start=time.perf_counter()
        synchronize(device)
        checkpoint=out/'model.pt'
        torch.save(dict(model=model.state_dict(),model_config=asdict(MODEL),completed_steps=len(history),seed=42),checkpoint)
        rows,timing=predict(model,validation,device,deadline)
        result=dict(status='COMPLETE',config=cfg,completed_steps=len(history),parameters=parameter_count(model),
                    train_seconds_excluding_validation=seconds,train_memory_segments=peaks,
                    tokens=sum(h['tokens'] for h in history),supervised_queries=sum(h['supervised_queries'] for h in history),
                    checkpoint_sha256=sha(checkpoint),metrics=metrics(rows,dict(counts=counts,key_counts=key_counts)),evaluation=timing,tiny_gate_passed=passed)
        dump(out/'predictions.json',rows)
    except Exception as exc:
        result=dict(status='FAILED',config=cfg,completed_steps=len(history),error=str(exc),
                    attempted_batch=attempted_batch,traceback=traceback.format_exc())
    dump(out/'training_counts.json',dict(counts=dict(counts),key_counts=dict(key_counts)))
    dump(out/'history.json',history);dump(out/'batch_indices.json',indices)
    result['wall_seconds']=time.perf_counter()-job_start
    dump(out/'result.json',result)
    return result,model


def verify_data(out):
    require_committed(out/'data_manifest.json')
    for name,h in load(out/'data_manifest.json').items():
        if sha(out/name)!=h:raise ValueError('Data manifest changed')


def tiny_phase(out, config, device, deadline):
    training=load(out/'data/tiny.json')
    cfg=dict(lr=.001,steps=600,supervision=1,curriculum=False)
    result,model=train_job(out/'tiny',cfg,{2:training},training,device,deadline,tiny=True)
    result['controls_status']='NOT_STARTED'
    dump(out/'tiny/phase_result.json',result)
    if result.get('tiny_gate_passed'):
        controls=[data.intervene(ex,k) for k in ('query','values','order','overwrite') for ex in training]
        novel=[]
        for i,(a,b) in enumerate([(0,2),(1,3),(2,0),(3,1)]):
            ex=data.encode([(3,131+a),(4,131+b)],[3],32,data.rng_for(22003,'tiny_novel',i),
                           split='tiny_control',index=i,tag='new_combinations',active_keys=2,active_values=4,associations=2)
            novel.extend([ex,data.relabel(ex,ex['tokens'][:-1]+[4],'new_combinations')])
        try:
            rows,timing=predict(model,training+controls+novel,device,deadline)
        except Exception as exc:
            result.update(controls_status='FAILED',controls_error=str(exc),controls_traceback=traceback.format_exc())
            dump(out/'tiny/phase_result.json',result)
            raise
        dump(out/'tiny/controls.json',dict(rows=rows,metrics=metrics(rows,training),measurement=timing))
        result['controls_status']='COMPLETE'
    elif time.perf_counter()<deadline-10:
        # Preregistered isolating diagnostic, never opens fresh-data phases.
        fallback,_=train_job(out/'tiny_single_example',dict(cfg,steps=300),{2:training[:1]},training[:1],device,deadline,tiny=True)
        result['single_example_diagnostic']=fallback['status']
    dump(out/'tiny/phase_result.json',result)
    if result['status']!='COMPLETE':raise RuntimeError('Tiny training failed; retained artifacts')
    return result


def load_banks(out, stage, cfg):
    return {a:load(out/'data'/stage/bank_name(cfg,a))[:cfg['pool_size']]
            for a in ((2,4) if cfg['curriculum'] else (2,))}


def calibrate(out, config, device, deadline):
    gate=load(out/'tiny/phase_result.json')
    if not gate.get('tiny_gate_passed') or gate.get('controls_status')!='COMPLETE':raise ValueError('Tiny gate/controls not passed')
    directory=out/'calibration';directory.mkdir(exist_ok=False)
    validation=load(out/'data/calibration_validation.json');records=[]
    for cfg in data.candidate_configs():
        if time.perf_counter()>=deadline:break
        banks=load_banks(out,'calibration',cfg)
        result,model=train_job(directory/cfg['id'],cfg,banks,validation,device,min(deadline,time.perf_counter()+65))
        del model
        records.append(result);dump(directory/'progress.json',records)
    eligible=[(i,r) for i,r in enumerate(records) if r['status']=='COMPLETE']
    if not eligible:raise ValueError('No complete exploratory candidate')
    i,best=max(eligible,key=lambda z:(z[1]['metrics']['groups']['all']['accuracy'],-z[0]))
    selection=dict(config=best['config'],candidate_index=i,metric='calibration validation query accuracy; earliest-ID tie break',
                   calibration_records=len(records),all_complete=len(eligible)==10,
                   validation_accuracy=best['metrics']['groups']['all']['accuracy'])
    dump(out/'selection.json',selection)
    return selection


def require_committed(path):
    relative=path.resolve().relative_to(ROOT)
    proc=subprocess.run(['git','show',f'HEAD:{relative}'],cwd=ROOT,capture_output=True)
    if proc.returncode or proc.stdout!=path.read_bytes():raise ValueError(f'Commit before final-test access: {relative}')


def final_train(out, config, device, deadline):
    require_committed(out/'selection.json')
    cfg=load(out/'selection.json')['config']
    result,model=train_job(out/'fresh',cfg,load_banks(out,'fresh',cfg),load(out/'data/fresh_validation.json'),device,deadline)
    del model
    if result['status']!='COMPLETE':raise RuntimeError('Fresh training failed; retained artifacts')
    return result


def final_evaluate(out, config, device, deadline):
    for name in ('selection.json','fresh/model.pt','fresh/result.json','fresh/training_counts.json','seal.json'):
        require_committed(out/name)
    if sha(out/'sealed_final.json')!=load(out/'seal.json')['sha256']:raise ValueError('Seal changed')
    directory=out/'final';directory.mkdir(exist_ok=False)
    examples=load(out/'sealed_final.json')  # First model-evaluation access, after weights committed.
    cfg=load(out/'selection.json')['config'];banks=load_banks(out,'fresh',cfg)
    data.assert_disjoint(*banks.values(),load(out/'data/fresh_validation.json'),examples)
    model=MemoryLM(MODEL).to(device)
    saved=torch.load(out/'fresh/model.pt',map_location=device,weights_only=True)
    if sha(out/'fresh/model.pt')!=load(out/'fresh/result.json')['checkpoint_sha256']:raise ValueError('Checkpoint changed')
    model.load_state_dict(saved['model'])
    rows,timing=predict(model,examples,device,deadline)
    score=metrics(rows,load(out/'fresh/training_counts.json'));dump(directory/'predictions.json',rows)
    primary=[score['groups'][tag] for tag in ('primary_A2','primary_A4')]
    accuracy=sum(g['correct'] for g in primary)/sum(g['total'] for g in primary)
    qp=score['query_pairs'];pair_accuracy=qp['both_correct']/qp['total']
    constant_accuracy=sum(g['constant_correct'] for g in primary)/sum(g['total'] for g in primary)
    qualified=accuracy>=.9 and pair_accuracy>=.9 and accuracy-constant_accuracy>=.5
    robust=qualified and all(g['accuracy']>=.9 for k,g in score['groups'].items() if k!='all')
    result=dict(status='COMPLETE',metrics=score,evaluation=timing,primary_accuracy=accuracy,
                paired_query_accuracy=pair_accuracy,primary_constant_accuracy=constant_accuracy,
                in_domain_qualified=qualified,all_strata_qualified=robust,
                checkpoint_sha256=sha(out/'fresh/model.pt'),model_frozen_at=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                seal_sha256=sha(out/'sealed_final.json'),limitation='Single-seed descriptive qualification, not architecture superiority or general LLM memory')
    dump(directory/'result.json',result)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=['prepare','tiny','calibrate','train-final','evaluate'],required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=parser.parse_args();out=Path(args.out);device=torch.device(args.device)
    config=load(ROOT/'experiments/EXP-002/config.json');setup(device)
    meta=provenance(device);start=time.perf_counter()
    if args.phase=='prepare':
        prepare(out,config);dump(out/'prepare_metadata.json',meta)
    else:
        verify_data(out)
        budget=config['budgets_seconds'][args.phase]
        deadline=start+budget
        meta.update(phase=args.phase,budget_seconds=budget)
        record=out/(args.phase+'_metadata.json')
        if record.exists():raise FileExistsError(record)
        dump(record,meta)
        functions={'tiny':tiny_phase,'calibrate':calibrate,'train-final':final_train,'evaluate':final_evaluate}
        try:
            outcome=functions[args.phase](out,config,device,deadline)
            meta['status']='COMPLETE'
            meta['outcome']={k:outcome[k] for k in ('tiny_gate_passed','all_complete','in_domain_qualified','all_strata_qualified') if k in outcome}
        except Exception as exc:
            meta.update(status='FAILED',error=str(exc),traceback=traceback.format_exc())
        meta['wall_seconds']=time.perf_counter()-start;dump(record,meta)
        if meta['status']!='COMPLETE':raise SystemExit(1)
    print(json.dumps(dict(phase=args.phase,status='COMPLETE',seconds=time.perf_counter()-start)))


if __name__=='__main__':main()
