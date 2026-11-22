"""Independent CPU recomputation of saved FP32-backward evidence. No GPU replay."""
from pathlib import Path
import json
import os
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
os.environ['CUDA_VISIBLE_DEVICES']=''
from tools import foundation_fp32_backward001 as gate


def audit():
    import torch
    from genesis.foundation_gdn import scan,triangular_chunk
    torch.set_num_threads(2)
    run=gate.RESULT/'run001';cfg=gate.settings()
    review=gate.read(gate.DESIGN/'PRE_RUN_REVIEW.json')
    gate.cache_audit.verify_manifest(review['source_sha256'])
    gate.cache_audit.verify_manifest(gate.read(gate.DESIGN/'PRESERVED_FILES.json')['sha256'])
    gate.cache_audit.verify_manifest(gate.read(ROOT/'experiments/FOUNDATION-KERNEL-MISSING-001/CACHE_REVIEW.json')['sha256'],gate.cache_audit.OLD_CACHE)
    raw=gate.read(gate.RESULT/'RAW_SHA256.json')['sha256'];gate.cache_audit.verify_manifest(raw)
    events=[json.loads(x) for x in (run/'events.jsonl').read_text().splitlines()] if (run/'events.jsonl').exists() else []
    witnessed=[x for x in events if x['stage']=='witness']
    for event in witnessed:assert gate.sha(run/event['path'])==event['sha256']
    assert len({x['path'] for x in witnessed})==len(witnessed)
    paths={x['path'] for x in witnessed}
    checks=[];covered=[];repeats={};oracles={}
    for case in cfg['cases']:
        data=torch.load(gate.EXP/'preflight'/(case+'.pt'),map_location='cpu',weights_only=True)
        xs=[x.double().requires_grad_(True) for x in data['inputs']]
        a,b=scan(*xs);c,d=triangular_chunk(*xs,chunk_size=16)
        ga=torch.autograd.grad(gate.objective(a,b),xs);gb=torch.autograd.grad(gate.objective(c,d),xs)
        assert torch.allclose(a,c,atol=1e-10,rtol=1e-9) and torch.allclose(b,d,atol=1e-10,rtol=1e-9)
        for x,y in zip(ga,gb):assert torch.allclose(x,y,atol=1e-10,rtol=1e-8)
        oracles[case]=(a,b,c,d,ga,gb)
        for repeat in range(2):
            tag='witnesses/'+case+'/repeat'+str(repeat)
            forward=tag+'/forward.pt';grad=tag+'/gradients.pt'
            if forward in paths:
                o=torch.load(run/forward,map_location='cpu',weights_only=True)
                for label,actual,expected in [('scan_output',o['output'],a),('scan_state',o['state'],b),('tri_output',o['output'],c),('tri_state',o['state'],d)]:
                    assert actual.dtype==torch.float32
                    r=gate.common.compare(actual,expected,cfg['tolerances']['fp32']['chunk']);assert r['pass_'],(case,label,r)
                    checks.append(dict(case=case,repeat=repeat,tensor=label,**r))
            if grad in paths:
                gs=torch.load(run/grad,map_location='cpu',weights_only=True)['gradients'];assert len(gs)==6
                for oracle_name,expected in [('scan',ga),('triangular',gb)]:
                    for name,g,e in zip(gate.NAMES,gs,expected):
                        assert torch.isfinite(g).all() and g.dtype==torch.float32 and g.norm()>0
                        r=gate.common.compare(g,e,cfg['tolerances']['fp32']['gradient'],cfg['gradient_relative_l2_limit']['fp32'])
                        assert r['pass_'],(case,repeat,name,r);checks.append(dict(case=case,repeat=repeat,tensor=name,oracle=oracle_name,**r))
                if repeat==1:
                    prev=repeats[case]
                    for name,x,y in zip(gate.NAMES,gs,prev):
                        r=gate.common.compare(x,y,cfg['tolerances']['fp32']['gradient'],cfg['gradient_relative_l2_limit']['fp32']);assert r['pass_']
                    covered.append(case)
                else:repeats[case]=gs
    watch=gate.read(run/'WATCHDOG.json');summary=gate.read(run/'SUMMARY.json');launch=gate.read(gate.RESULT/'LAUNCH_EXIT.json')
    assert launch['outer_wall_s']<300 and watch['elapsed_s']<300
    assert watch['owned_remaining']==[] and watch['cleanup_errors']==[]
    assert not (run/'HARD_DEADLINE.jsonl').read_text()
    parent=[json.loads(s) for s in (run/'parent.jsonl').read_text().splitlines()]
    worker_count=sum(x['event']=='spawn' and x.get('name')=='worker' for x in parent)
    assert worker_count<=1
    alloc=[x for x in events if x['stage']=='allocator_bytes'];free=[x for x in events if x['stage']=='cuda_bytes']
    final=any(x.get('where')=='final_observation' for x in alloc)
    if alloc:assert max(x['peak_allocated']-x['baseline'] for x in alloc)<=cfg['max_additional_allocated_bytes']
    if free:assert min(x['free_bytes'] for x in free)>=cfg['min_cuda_free_bytes']
    timings=[x for x in events if x['stage']=='timing']
    for t in timings:
        assert len(t['samples'])==5 and all(x['wall_s']>0 and x['gpu_ms']>0 for x in t['samples'])
    if summary['FP32_GATE']=='GO':
        assert launch['exit_code']==0 and worker_count==1 and covered==cfg['cases'] and final and len(timings)==4
    assert not torch.cuda.is_initialized() and 'fla' not in sys.modules and 'triton' not in sys.modules
    gradient_checks=[x for x in checks if 'oracle' in x]
    return dict(audit='PASS',scope='Saved FP32 evidence only; no GPUreplay',fp32_gate=summary['FP32_GATE'],
        overall_primitive_gate='PARTIAL',bf16='NOT_TESTED',worker_count=worker_count,covered_cases=covered,witness_files=len(witnessed),tensor_checks=len(checks),
        max_gradient_abs=max((x['max_abs'] for x in gradient_checks),default=None),
        max_gradient_tolerance_ratio=max((x['max_tolerance_ratio'] for x in gradient_checks),default=None),
        max_gradient_relative_l2=max((x['relative_l2'] for x in gradient_checks),default=None),
        peak_allocated_bytes=max((x['peak_allocated'] for x in alloc),default=None),peak_reserved_bytes=max((x['peak_reserved'] for x in alloc),default=None),
        final_memory_saved=final,final_cuda_free_bytes=next((x['free_bytes'] for x in reversed(free) if x['where']=='final_observation'),None),
        outer_wall_s=launch['outer_wall_s'],timings=timings,numerical_checks=checks,cuda_initialized=False)

if __name__=='__main__':print(json.dumps(audit(),indent=2))
