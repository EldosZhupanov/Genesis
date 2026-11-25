"""CPU-only phase-aware oracle/witness verification; never imports GPU backend."""
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from tools import foundation_bf16_prepare001 as p

def audit(run=None):
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    from genesis.foundation_gdn import scan,triangular_chunk
    torch.set_num_threads(2)
    checks=0;fixture_metrics=[]
    for case in ('unit','negative'):
        data=torch.load(p.DESIGN/('fixture_'+case+'.pt'),map_location='cpu',weights_only=True)
        assert p.sha(p.ROOT/data['source_fixture'])==data['source_sha256']
        for prefix in ('original','quantized'):
            inputs=data['original_inputs' if prefix=='original' else 'inputs']
            for name,fn in [('scan',scan),('triangular',triangular_chunk)]:
                xs=[x.double().requires_grad_(True) for x in inputs];o,s=fn(*xs)
                grad=torch.autograd.grad(o.square().mean()+s.square().mean(),xs)
                expected=data[prefix][name]
                for a,b in zip([o,s,*grad],[expected['output'],expected['state'],*expected['gradients']]):
                    assert torch.allclose(a,b,atol=1e-12,rtol=1e-10);checks+=1
                if run is not None:
                    from tools.foundation_bf16_001 import checked,settings
                    c=settings()
                    for repeat in range(2):
                        location=Path(run)/'witnesses'/case/('repeat'+str(repeat))
                        if prefix=='quantized':
                            for kind in ('recurrent','chunk'):
                                f=torch.load(location/(kind+'.pt'),map_location='cpu',weights_only=True)
                                checked(f['output'],o,c['tolerances'][kind],dtype=torch.bfloat16)
                                checked(f['state'],s,c['tolerances']['state'],dtype=torch.float32);checks+=2
                            gs=torch.load(location/'gradients.pt',map_location='cpu',weights_only=True)['gradients']
                            assert len(gs)==6
                            for i,(a,b) in enumerate(zip(gs,grad)):
                                assert a.double().norm()>0
                                checked(a,b,c['tolerances']['gradient'],c['gradient_relative_l2_limit'],inputs[i].dtype);checks+=1
        fixture_metrics.append(dict(case=case,inputs=[str(x.dtype) for x in data['inputs']]))
    if run is not None:
        # Post-run allows new JIT files but refuses any changed seed/source file.
        from tools.foundation_bf16_001 import verify_frozen
        verify_frozen('post-run')
        events=[json.loads(s) for s in (Path(run)/'events.jsonl').read_text().splitlines()]
        witnesses=[x for x in events if x['stage']=='witness']
        assert len(witnesses)==len({x['path'] for x in witnesses})==17
        for w in witnesses:
            witness=(Path(run)/w['path']).resolve();witness.relative_to((Path(run)/'witnesses').resolve())
            assert p.sha(witness)==w['sha256']
    assert not torch.cuda.is_initialized() and 'fla' not in sys.modules and 'triton' not in sys.modules
    return dict(status='CPU_AUDIT_PASS',scope='Preparation references' if run is None else 'Saved result numerical subset; not full GPU gate classification',
                checks=checks,fixtures=fixture_metrics,cuda_initialized=False,GPU_BF16='NOT_TESTED' if run is None else 'SAVED_EVIDENCE_ONLY')
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1]) if len(sys.argv)>1 else None),indent=2))
