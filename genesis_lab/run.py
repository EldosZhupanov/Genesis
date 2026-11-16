"""Bounded exploratory runner. Equal examples/steps, NOT equal FLOPs or time."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import hashlib
import json
from pathlib import Path
import platform
import random
import subprocess
import time
import traceback
import torch
from .data import Task, batch, oracle
from .models import FAMILIES, RecallModel, match_widths, parameter_count


def digest(x):
    return hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest()


def git_info(root):
    def git(*args):
        p=subprocess.run(['git',*args],cwd=root,capture_output=True,text=True)
        return p.stdout.strip() if p.returncode==0 else None
    return {'commit':git('rev-parse','HEAD'),'status':git('status','--porcelain')}


def sync(device):
    if device.type=='cuda':torch.cuda.synchronize(device)


def evaluate(model,task,cfg,device,deadline,ablation=None):
    results=[]
    model.eval()
    original=model.ablation
    if ablation:model.ablation=ablation
    try:
        with torch.no_grad():
            for length in cfg['eval_lengths']:
                predictions=[];labels=[];input_hashes=[];forward_seconds=0
                for start in range(0,cfg['eval_examples'],cfg['batch_size']):
                    if time.monotonic()>deadline:raise TimeoutError('global run budget exhausted')
                    size=min(cfg['batch_size'],cfg['eval_examples']-start)
                    x,y=batch(task,length,cfg['data_seed'],'smoke_eval' if cfg['purpose']=='engineering_smoke' else 'qualification',start,size)
                    if any(oracle(tokens.tolist(),task)!=int(label) for tokens,label in zip(x,y)):
                        raise RuntimeError('dataset oracle mismatch')
                    input_hashes.append(digest(x));xd=x.to(device)
                    sync(device);t=time.perf_counter();logits=model(xd);sync(device)
                    forward_seconds+=time.perf_counter()-t
                    if not torch.isfinite(logits).all():raise RuntimeError('nonfinite evaluation output')
                    predictions.extend(logits.argmax(-1).cpu().tolist());labels.extend(y.tolist())
                results.append({'length':length,'predictions':predictions,'labels':labels,
                    'correct':sum(p==y for p,y in zip(predictions,labels)),
                    'total':len(labels),'accuracy':sum(p==y for p,y in zip(predictions,labels))/len(labels),
                    'input_hashes':input_hashes,'forward_seconds':forward_seconds,
                    'timing_scope':'forward only, no transfers/data generation; diagnostic, not benchmark'})
    finally:model.ablation=original
    return results


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True);parser.add_argument('--out',required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=parser.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    if cfg['purpose'] not in ['engineering_smoke','exploratory_qualification']:
        raise ValueError('Only exploratory runs supported; confirmatory protocol required separately')
    if min(cfg['steps'],cfg['batch_size'],cfg['eval_examples'],cfg['budget_seconds'])<1:
        raise ValueError('positive counts required')
    if len(set(cfg['seeds']))!=len(cfg['seeds']):raise ValueError('duplicate seeds')
    task=Task(**cfg['task']);device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('requested CUDA unavailable')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    root=Path(__file__).resolve().parents[1];out=Path(args.out)
    provenance=git_info(root)
    if not provenance['commit'] or provenance['status']:
        raise RuntimeError('Commit source/config in a clean Git tree before running')
    config_path=Path(args.config).resolve()
    config_relative=config_path.relative_to(root)
    tracked=subprocess.run(['git','ls-files','--error-unmatch',str(config_relative)],cwd=root,capture_output=True)
    if tracked.returncode:raise RuntimeError('Config must be Git-tracked before running')
    out.mkdir(parents=True,exist_ok=False)  # No evidence overwrite.
    source_hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted((root/'genesis_lab').glob('*.py'))}
    widths=match_widths(task,cfg['target_parameters'],cfg['layers'],4,cfg['window'])
    if max(v['relative_error'] for v in widths.values())>cfg['parameter_tolerance']:
        raise ValueError('parameter match outside configured tolerance')
    metadata={'config':cfg,'config_sha256':hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
        'config_path':str(config_relative),
        'source_hashes':source_hashes,'git':provenance,'torch':torch.__version__,
        'cuda_runtime':torch.version.cuda,'device':str(device),'platform':platform.platform(),
        'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
        'parameter_matching':widths,'comparison_scope':'equal steps/examples; compute and wall costs NOT matched',
        'started_unix':time.time()}
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (out/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    deadline=time.monotonic()+cfg['budget_seconds'];failed=False
    for seed in cfg['seeds']:
        for family in FAMILIES:
            record={'family':family,'seed':seed,'status':'IN_PROGRESS'};started=time.monotonic()
            try:
                if started>deadline:raise TimeoutError('global run budget exhausted')
                random.seed(seed);torch.manual_seed(seed)
                if device.type=='cuda':torch.cuda.manual_seed_all(seed);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(device)
                model=RecallModel(family,task.vocab,task.values,widths[family]['width'],cfg['layers'],4,cfg['window']).to(device)
                opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
                record['parameters']=parameter_count(model);record['width']=widths[family]['width']
                losses=[];hashes=[];model.train();sync(device);train_start=time.perf_counter()
                for step in range(cfg['steps']):
                    if time.monotonic()>deadline:raise TimeoutError('global run budget exhausted')
                    x,y=batch(task,cfg['train_length'],cfg['data_seed'],'train',step*cfg['batch_size'],cfg['batch_size'])
                    hashes.append(digest(x));x=x.to(device);y=y.to(device)
                    opt.zero_grad(set_to_none=True);loss=torch.nn.functional.cross_entropy(model(x),y)
                    if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
                    loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                    if not torch.isfinite(norm):raise RuntimeError('nonfinite gradients')
                    opt.step();losses.append(loss.item())
                sync(device)
                record.update(train_seconds=time.perf_counter()-train_start,losses=losses,train_input_hashes=hashes,
                              train_tokens=cfg['steps']*cfg['batch_size']*cfg['train_length'])
                record['evaluation']=evaluate(model,task,cfg,device,deadline)
                if family=='hgm' and cfg.get('ablation_diagnostics',False):
                    record['inference_ablations']={a:evaluate(model,task,cfg,device,deadline,a)
                                                  for a in ['fixed_half','attention_only','memory_only']}
                record['cuda_peak_allocated_bytes']=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None
                record['cuda_peak_reserved_bytes']=torch.cuda.max_memory_reserved(device) if device.type=='cuda' else None
                # Checkpoint is local, optional, and never used to select best validation run.
                if cfg.get('save_checkpoints',False):
                    cp=out/'checkpoints';cp.mkdir(exist_ok=True)
                    checkpoint=cp/f'{family}_{seed}.pt'
                    with checkpoint.open('xb') as handle:
                        torch.save({'model':model.state_dict(),'family':family,'width':record['width'],'config':cfg,'seed':seed},handle)
                    record['checkpoint']=str(checkpoint.relative_to(out))
                record['status']='COMPLETE'
                del opt,model
            except Exception as exc:
                failed=True;record.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
            record['wall_seconds']=time.monotonic()-started
            (out/f'{family}_{seed}.json').write_text(json.dumps(record,indent=2)+'\n')
            print(f"{family} seed={seed} {record['status']} {record['wall_seconds']:.2f}s",flush=True)
    manifest={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(out.rglob('*')) if p.is_file()}
    (out/'hashes.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if failed:raise SystemExit(1)


if __name__=='__main__':main()
