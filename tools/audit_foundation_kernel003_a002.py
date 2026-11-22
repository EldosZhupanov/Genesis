"""CPU-only recomputation of frozen A002 witnesses. Never executes FLA/CUDA.

No rerun authorization. Reads raw evidence unchanged; writes JSON only to stdout.
"""
from pathlib import Path
import collections
import hashlib
import json
import os
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
os.environ['CUDA_VISIBLE_DEVICES']=''


def read(path):return json.loads(Path(path).read_text())
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit():
    import torch
    from genesis.foundation_gdn import scan,triangular_chunk
    torch.set_num_threads(2)
    base=ROOT/'results/foundation_kernel_003/A002';run=base/'run001'
    exp=ROOT/'experiments/FOUNDATION-KERNEL-003'
    amend=exp/'amendments/A002';cfg=read(amend/'CONFIG.json')
    for path,h in read(base/'RAW_SHA256.json')['sha256'].items():assert digest(ROOT/path)==h,path
    sources=read(amend/'PRE_RUN_REVIEW.json')['source_sha256']
    for path,h in sources.items():assert digest(ROOT/path)==h,path
    protected=read(amend/'PRESERVED_FILES.json')['sha256']
    for path,h in protected.items():assert digest(ROOT/path)==h,path
    events=[json.loads(x) for x in (run/'events.jsonl').read_text().splitlines()]
    parent=[json.loads(x) for x in (run/'parent.jsonl').read_text().splitlines()]
    witness_events=[x for x in events if x['stage']=='witness']
    paths={x['witness_path'] for x in witness_events}
    assert len(paths)==len(witness_events)==250
    assert paths=={str(p.relative_to(run)) for p in (run/'witnesses').rglob('*.pt')}
    for x in witness_events:assert digest(run/x['witness_path'])==x['sha256']
    assert sum(x['event']=='spawn' and x.get('name')=='worker' for x in parent)==1
    assert read(base/'CAMPAIGN_CLAIM.json')['output']==str(run)
    watch=read(run/'WATCHDOG.json');launch=read(base/'LAUNCH_EXIT.json')
    assert watch['owned_remaining']==[] and watch['cleanup_errors']==[]
    assert watch['first_error']['type']=='TimeoutError'
    outer=float(next(x.split()[1] for x in launch['outer_time'].splitlines() if x.startswith('real ')))
    assert outer<300 and watch['elapsed_s']<300
    hard=(run/'HARD_DEADLINE.jsonl').read_text()
    assert launch['exit_code']==2 and not hard
    # Do not use missing-worker SUMMARY placeholders as contrary evidence to
    # the completed, hashed FP32 witnesses. Coverage is explicit below.
    assert read(run/'SUMMARY.json')['OVERALL_KERNEL_GATE']=='PARTIAL'
    assert not (run/'WORKER_SUMMARY.json').exists()
    cache={};records=[];oracle_pairs=0
    def load(path):return torch.load(path,map_location='cpu',weights_only=True)
    def check(got,expected,tol,label):
        assert got.shape==expected.shape,label
        assert torch.isfinite(got).all() and torch.isfinite(expected).all(),label
        err=(got.double()-expected.double()).abs()
        bound=tol['atol']+tol['rtol']*expected.double().abs()
        ratio=(err/bound).max().item()
        assert (err<=bound).all(),(label,err.max().item(),ratio)
        return dict(label=label,max_abs=err.max().item(),max_tolerance_ratio=ratio)
    def inputs(case):
        if case not in cache:
            data=load(exp/'preflight'/(case+'.pt'))
            cache[case]=data['inputs']
        return [x.clone() for x in cache[case]]
    for event in witness_events:
        name=event['witness_path'];p=Path(name);data=load(run/p)
        if p.name=='SDPA.pt':
            assert data['output'].shape==(1,2,16,32) and data['output'].dtype==torch.float32
            assert torch.equal(data['output'],torch.ones_like(data['output']))
            continue
        case=p.parts[1];xs=inputs(case)
        if p.name=='gradient_forward.pt':kind='chunk';part='full'
        else:kind=p.parts[2];part=p.stem
        T=xs[0].shape[1];cut=T//2
        if part=='left':xs=[x[:,:cut] for x in xs[:5]]+[xs[5]]
        elif part=='right':
            left=load(run/'witnesses'/case/kind/'left.pt')
            xs=[x[:,cut:] for x in xs[:5]]+[left['state']]
        elif part.startswith('token'):
            t=int(part[5:]);h=xs[5] if t==0 else load(run/'witnesses'/case/kind/f'token{t-1:02d}.pt')['state']
            xs=[x[:,t:t+1] for x in xs[:5]]+[h]
        elif part=='altered':xs[2][:,cut:]*=-3
        elif part not in ('full','repeat','no_final'):raise AssertionError(name)
        with torch.no_grad():
            args=[x.double() for x in xs]
            o,h=scan(*args);a,b=triangular_chunk(*args,chunk_size=16)
            assert torch.allclose(o,a,atol=1e-10,rtol=1e-9)
            assert torch.allclose(h,b,atol=1e-10,rtol=1e-9)
            oracle_pairs+=1
            tol=cfg['tolerances'][case.split('_')[0]][kind]
            for which,expected,other in [('output',o,a),('state',h,b)]:
                got=data[which]
                if part=='no_final' and which=='state':assert got is None;continue
                assert got.dtype==torch.float32,name+'/'+which
                records.append(check(got,expected,tol,name+'/'+which))
                check(got,other,tol,name+'/'+which+'/triangular')
        if part=='repeat':
            full=load(run/'witnesses'/case/kind/'full.pt')
            assert torch.equal(data['output'],full['output'])
    matrix=collections.Counter((x['case']['dtype'],x['kind']) for x in events if x['stage']=='case_pass')
    assert matrix=={('fp32','recurrent'):16,('fp32','chunk'):16}
    assert not any(x['stage'] in ('gradient_case_pass','backward_completed','timing') for x in events)
    reported=[x for x in events if x['stage']=='comparison']
    assert len(reported)==192 and all(x['pass_'] for x in reported)
    # Final runtime memory snapshot is absent: do not certify the lifetime peak.
    memory=[x for x in events if x['stage']=='allocator_bytes']
    cuda=[x for x in events if x['stage']=='cuda_bytes']
    assert all(x['peak_allocated']-x['baseline']<=cfg['max_additional_allocated_bytes'] for x in memory)
    assert all(x['free_bytes']>=cfg['min_cuda_free_bytes'] for x in cuda)
    assert not any(x.get('where')=='final_observation' for x in cuda)
    assert 'fla' not in sys.modules and 'triton' not in sys.modules
    assert not torch.cuda.is_initialized()
    return dict(audit='PASS',scope='Saved FP32 forward evidence only; no GPU re-execution',
        source_hashes=len(sources),protected_hashes=len(protected),raw_hashes=len(read(base/'RAW_SHA256.json')['sha256']),
        witness_files=len(paths),oracle_pairs=oracle_pairs,tensor_comparisons=len(records),
        max_abs_error=max(x['max_abs'] for x in records),
        max_tolerance_ratio=max(x['max_tolerance_ratio'] for x in records),
        max_abs_by_kind={kind:max(x['max_abs'] for x in records if '/'+kind+'/' in x['label']) for kind in ('recurrent','chunk')},
        outer_wall_s=outer,parent_elapsed_s=watch['elapsed_s'],
        observed_peak_allocated_bytes=max(x['peak_allocated'] for x in memory),
        observed_peak_reserved_bytes=max(x['peak_reserved'] for x in memory),
        min_observed_cuda_free_bytes=min(x['free_bytes'] for x in cuda),
        final_peak_known=False,steady_latency_available=False,
        status=dict(CUDA_EXECUTION='PASS',FLA_IMPORT='PASS',RECURRENT_KERNEL='PASS',CHUNK_KERNEL='PASS',
                    GRADIENTS='NOT_TESTED',BF16='NOT_TESTED',MEMORY_BUDGET='NOT_TESTED',OVERALL_KERNEL_GATE='PARTIAL'),
        component_scope='RECURRENT/CHUNK PASS applies only to full FP32 matrix, not BF16 or backward',
        first_obstacle='Absolute parent work deadline while first backward JIT compilation was in progress',
        cuda_initialized=False,fla_imported=False,triton_imported=False)

if __name__=='__main__':print(json.dumps(audit(),indent=2))
