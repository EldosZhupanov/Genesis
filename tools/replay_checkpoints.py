"""Post-run integrity check: reload every saved model and reproduce predictions.

This reuses the model implementation, so it is NOT an independent mathematical
implementation or a fresh statistical replication. No training is performed.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import hashlib
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from genesis_lab.analyze import analyze
from genesis_lab.data import Task, sample, oracle
from genesis_lab.models import FAMILIES, RecallModel, parameter_count


def replay(directory,device):
    directory=Path(directory)
    audit=analyze(directory)
    if audit['audit']!='PASS':raise ValueError('cannot replay incomplete run')
    cfg=json.loads((directory/'config.json').read_text());task=Task(**cfg['task'])
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    namespace='smoke_eval' if cfg['purpose']=='engineering_smoke' else 'qualification'
    manifest=json.loads((directory/'hashes.json').read_text())
    checks=[];total=0
    for seed in cfg['seeds']:
        for family in FAMILIES:
            record=json.loads((directory/f'{family}_{seed}.json').read_text())
            name=record['checkpoint'];path=directory/name
            if hashlib.sha256(path.read_bytes()).hexdigest()!=manifest[name]:raise ValueError('checkpoint hash mismatch')
            state=torch.load(path,map_location='cpu',weights_only=True)
            if (state['family'],state['seed'],state['config'],state['width'])!=(family,seed,cfg,record['width']):
                raise ValueError('checkpoint identity mismatch')
            model=RecallModel(family,task.vocab,task.values,record['width'],cfg['layers'],4,cfg['window']).to(device)
            model.load_state_dict(state['model'],strict=True);model.eval()
            if parameter_count(model)!=record['parameters']:raise ValueError('parameter count mismatch')
            with torch.no_grad():
                for row in record['evaluation']:
                    actual=[]
                    for start in range(0,cfg['eval_examples'],cfg['batch_size']):
                        examples=[sample(task,row['length'],cfg['data_seed'],namespace,i)
                                  for i in range(start,min(start+cfg['batch_size'],cfg['eval_examples']))]
                        tokens=torch.tensor([x for x,_ in examples],dtype=torch.long,device=device)
                        for x,y in examples:
                            if oracle(x,task)!=y:raise ValueError('label mismatch')
                        logits=model(tokens)
                        if not torch.isfinite(logits).all():raise ValueError('nonfinite replay')
                        actual.extend(logits.argmax(-1).cpu().tolist())
                    if actual!=row['predictions']:raise ValueError(f'prediction mismatch: {family}/{seed}/{row["length"]}')
                    total+=len(actual)
            checks.append({'family':family,'seed':seed,'status':'PASS'})
            del model,state
    return {'status':'PASS','device':str(device),'checkpoints':len(checks),'predictions':total,
            'checks':checks,'scope':'Same-implementation checkpoint replay, not independent model validation or training replication'}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('directory')
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda');args=parser.parse_args()
    print(json.dumps(replay(args.directory,torch.device(args.device)),indent=2))
