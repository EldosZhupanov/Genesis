"""CPU-only post-freeze BF16 evidence analysis. No GPU replay/backend import."""
import json
import os
from pathlib import Path
import statistics
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
os.environ['CUDA_VISIBLE_DEVICES']=''
from tools import foundation_bf16_prepare001 as p
RUN=ROOT/'results/foundation_bf16_001/run001'

def analysis(run=RUN):
    import torch
    from genesis.foundation_gdn import scan,triangular_chunk
    from tools import foundation_bf16_001 as g
    torch.set_num_threads(2);c=g.settings()
    p.verify(p.read(run/'RAW_SHA256.json')['sha256'])
    assert g.verify_frozen('post-run')
    p.verify(p.read(p.DESIGN/'CPU_EVIDENCE_SHA256.json')['sha256'])
    events=[json.loads(s) for s in (run/'events.jsonl').read_text().splitlines()]
    by=lambda stage:[x for x in events if x['stage']==stage]
    intake=by('intake')[0]
    assert intake['sm']==[8,9] and '4050' in intake['name']
    assert intake['uuid']==c['expected_gpu_uuid'].removeprefix('GPU-')
    assert intake['torch']=='2.13.0+cu130'
    assert by('backend')[0]['fla']=='0.6.0' and by('backend')[0]['triton']=='3.7.1'
    assert all(x['execution_scope']=='GPU' for x in events)
    assert not by('error') and not by('compiler_error')
    assert len({x['pid'] for x in events})==1
    assert all(a['monotonic_ns']<=b['monotonic_ns'] for a,b in zip(events,events[1:]))
    witnessed=by('witness');assert len(witnessed)==len({w['path'] for w in witnessed})==17
    for w in witnessed:
        witness=(run/w['path']).resolve();witness.relative_to((run/'witnesses').resolve());assert p.sha(witness)==w['sha256']
    assert {str(f.relative_to(run)) for f in (run/'witnesses').rglob('*.pt')}=={w['path'] for w in witnessed}
    ledger=[];norms=[];repeatability=[];oracle_checks=[]
    def record(label,a,b,tol,rel=None,dtype=None,original=None):
        metric=g.checked(a,b,tol,rel,dtype);a=a.double();b=b.detach().double();rounded=b.to(dtype or (torch.bfloat16 if a.shape==(1,64,2,32) else torch.float32)).double()
        # Actual dtype matters; pass it explicitly at every call site below.
        row=dict(label=label,**metric,interface_rounding_max_abs=float((rounded-b).abs().max()),residual_to_rounded_reference_max_abs=float((a-rounded).abs().max()))
        if original is not None:
            original=original.detach().double();delta=b-original;rounding=rounded-b;residual=a-rounded
            row.update(input_quantization_max_abs=float(delta.abs().max()),input_quantization_relative_l2=float(delta.norm()/original.norm().clamp_min(1e-30)),
                total_error_vs_original_max_abs=float((a-original).abs().max()),decomposition_identity_residual=float(((a-original)-delta-rounding-residual).abs().max()))
        ledger.append(row)
    for case in c['cases']:
        data=torch.load(p.DESIGN/('fixture_'+case+'.pt'),map_location='cpu',weights_only=True);refs={}
        g.validate_inputs(data['inputs'],case)
        for prefix,values in [('original',data['original_inputs']),('quantized',data['inputs'])]:
            refs[prefix]={}
            for label,fn in [('scan',scan),('triangular',triangular_chunk)]:
                xs=[x.double().requires_grad_(True) for x in values];o,s=fn(*xs)
                grads=torch.autograd.grad(o.square().mean()+s.square().mean(),xs)
                refs[prefix][label]=dict(output=o.detach(),state=s.detach(),gradients=[x.detach() for x in grads])
                saved=data[prefix][label]
                for name,a,b in [('output',o,saved['output']),('state',s,saved['state']),*[(n,a,b) for n,a,b in zip(p.NAMES,grads,saved['gradients'])]]:
                    assert torch.allclose(a,b,atol=1e-12,rtol=1e-10)
                    oracle_checks.append(dict(case=case,prefix=prefix,oracle=label,tensor=name,max_abs=float((a.detach()-b.detach()).abs().max())))
        previous=None
        for repeat in range(2):
            tag=case+'/repeat'+str(repeat);directory=run/'witnesses'/case/('repeat'+str(repeat))
            f={kind:torch.load(directory/(kind+'.pt'),map_location='cpu',weights_only=True) for kind in ['recurrent','continuation','chunk','gradients']}
            rec,chunk,cont=f['recurrent'],f['chunk'],f['continuation']
            assert cont['prefix_output'].dtype==cont['suffix_output'].dtype==torch.bfloat16
            assert cont['prefix_state'].dtype==cont['state'].dtype==torch.float32
            record(tag+'/continuation/output',torch.cat([cont['prefix_output'],cont['suffix_output']],1),rec['output'],c['tolerances']['recurrent'],dtype=torch.bfloat16)
            record(tag+'/continuation/state',cont['state'],rec['state'],c['tolerances']['state'],dtype=torch.float32)
            for oracle,ref in refs['quantized'].items():
                original=refs['original'][oracle]
                for kind,actual in [('recurrent',rec),('chunk',chunk)]:
                    record(tag+'/'+oracle+'/'+kind+'/output',actual['output'],ref['output'],c['tolerances'][kind],dtype=torch.bfloat16,original=original['output'])
                    record(tag+'/'+oracle+'/'+kind+'/state',actual['state'],ref['state'],c['tolerances']['state'],dtype=torch.float32,original=original['state'])
            record(tag+'/chunk-vs-recurrent/state',chunk['state'],rec['state'],c['tolerances']['state'],dtype=torch.float32)
            gs=f['gradients']['gradients'];assert len(gs)==6
            for i,(name,a) in enumerate(zip(p.NAMES,gs)):
                assert torch.isfinite(a).all() and a.double().norm()>0
                norms.append(dict(case=case,repeat=repeat,tensor=name,dtype=str(a.dtype),norm=float(a.double().norm())))
                for oracle,ref in refs['quantized'].items():
                    record(tag+'/'+oracle+'/'+name,a,ref['gradients'][i],c['tolerances']['gradient'],c['gradient_relative_l2_limit'],data['inputs'][i].dtype,refs['original'][oracle]['gradients'][i])
            if previous is not None:
                repeatability.append(dict(case=case,bitwise_equal=all(torch.equal(a,b) for a,b in zip(gs,previous))))
                for i,(name,a,b) in enumerate(zip(p.NAMES,gs,previous)):record(tag+'/repeat/'+name,a,b,c['tolerances']['gradient'],c['gradient_relative_l2_limit'],data['inputs'][i].dtype)
            previous=gs
    assert len(oracle_checks)==64 and len(ledger)==104 and len(norms)==24
    raw_checks={x['label']:x for x in by('comparison')};assert len(raw_checks)==104
    for row in ledger:
        for key in ('max_abs','relative_l2','max_tolerance_ratio'):
            assert abs(row[key]-raw_checks[row['label']][key])<1e-10,(row['label'],key)
    raw_round={x['label']:x for x in by('rounding_decomposition')};assert len(raw_round)==104
    for row in ledger:
        for key in ('interface_rounding_max_abs','residual_to_rounded_reference_max_abs'):
            assert abs(row[key]-raw_round[row['label']][key])<1e-10
    assert all(x['pass_'] and x['finite'] for x in by('comparison'))
    assert len(by('gradient_pass'))==4 and len(by('gradient_norm'))==24 and len(by('repeatability'))==2
    summary=p.read(run/'SUMMARY.json');watch=p.read(run/'WATCHDOG.json');launch=p.read(run/'execution/LAUNCH_EXIT.json')
    manifest=p.read(p.DESIGN/'EXECUTION_MANIFEST.json')
    assert p.sha(p.DESIGN/'EXECUTION_MANIFEST.json')=='b1957afb0536fc9857bc46b7bd3226f6a5bbf25011d0efcf9151aeb5fe7aa5e0'
    assert manifest['pre_run_review_sha256']==p.sha(p.DESIGN/'PRE_RUN_REVIEW.json')
    claim=p.read(run.parent/'CAMPAIGN_CLAIM.json');pointer=p.read(run/'execution/AUTHORIZATION_POINTER.json');metadata=p.read(run/'metadata.json')
    assert claim['authorization_sha256']==pointer['sha256']
    assert metadata['git_commit']==claim['git_commit']=='0a178d9b66eb408d74bf785b6a2464699e18afe4'
    assert metadata['source_map_sha256']==manifest['source_map_sha256'] and metadata['config']==c
    approval=metadata['authorization']
    for key,value in manifest['owner_approval_required_fields'].items():
        if key=='execution_manifest_sha256':assert approval[key]==p.sha(p.DESIGN/'EXECUTION_MANIFEST.json')
        elif key=='owner_instruction':assert bool(approval[key])
        else:assert approval[key]==value
    assert launch['command']==manifest['proposed_command'][:2]+[pointer['path']]
    if Path(pointer['path']).exists():assert p.sha(pointer['path'])==pointer['sha256']
    assert launch['exit_code']==0 and launch['retry'] is False and launch['outer_wall_s']<=1200
    assert summary['BF16_GATE']=='GO' and summary['OVERALL_PRIMITIVE_GATE']=='GO'
    assert watch['owned_remaining']==[] and watch['cleanup_errors']==[] and watch['first_error'] is None
    assert not (run/'HARD_DEADLINE.jsonl').read_text()
    parent=[json.loads(s) for s in (run/'parent.jsonl').read_text().splitlines()]
    assert sum(x['event']=='spawn' and x.get('name')=='worker' for x in parent)==1
    started=next(x['campaign_started'] for x in parent if 'campaign_started' in x)
    work_end=max(x['monotonic_ns'] for x in events)/1e9-started
    cleanup_end=max(x['monotonic']-started for x in parent if x['event']=='cleanup_settled')
    assert work_end<1160 and cleanup_end<1190 and watch['whole_elapsed_s']<1200
    alloc,free=by('allocator_bytes'),by('cuda_bytes')
    peak=max(x['peak_allocated']-x['baseline'] for x in alloc);minfree=min(x['free_bytes'] for x in free)
    assert peak<=c['max_additional_allocated_bytes'] and minfree>=c['min_cuda_free_bytes']
    for sample in [by('intake')[0]['native'],by('native_final')[0]['queries']]:
        assert sample['driver']['free_bytes']==sample['runtime']['free_bytes']
        for api in ('driver','runtime'):assert sample[api]['memory_status']==0 and sample[api]['free_bytes']>=c['min_cuda_free_bytes']
    compiler=by('compiler_return');assert len(compiler)==len(by('compiler_begin'))==65
    seed=p.read(p.DESIGN/'CACHE_SEED.json');eligible={x['hash']:x for x in seed['groups']}
    for e in compiler:
        metadata=[]
        for f in g.PRIVATE.glob('*/'+e['kernel']+'.json'):
            m=p.read(f)
            if m.get('hash')==e['hash']:metadata.append((f,m))
        assert len(metadata)==1
        f,m=metadata[0];assert m['target']['arch']==89 and m['triton_version']=='3.7.1'
        assert p.sha(f.with_suffix('.cubin'))==e['cubin_sha256']
        if e['cache_status']=='EXACT_INHERITED_HIT':assert eligible[e['hash']]['cubin_sha256']==e['cubin_sha256']
    timings=by('timing');saved=torch.load(run/'witnesses/timings.pt',map_location='cpu',weights_only=True)['timings']
    assert len(timings)==len(saved)==6
    timing_rows=[]
    for t,s in zip(timings,saved):
        assert all(t[k]==s[k] for k in ['case','operation','samples'])
        assert len(t['samples'])==5 and all(x['gpu_ms']>0 and x['wall_s']>0 for x in t['samples'])
        timing_rows.append(dict(case=t['case'],operation=t['operation'],samples=t['samples'],median_gpu_ms=statistics.median(x['gpu_ms'] for x in t['samples']),
            min_gpu_ms=min(x['gpu_ms'] for x in t['samples']),max_gpu_ms=max(x['gpu_ms'] for x in t['samples']),median_wall_ms=statistics.median(x['wall_s']*1000 for x in t['samples'])))
    assert not torch.cuda.is_initialized() and 'fla' not in sys.modules and 'triton' not in sys.modules
    return dict(audit='PASS',scope='CPU-only full raw evidence recomputation, no GPU replay',ledger=ledger,oracle_checks=oracle_checks,norms=norms,repeatability=repeatability,
        whole_elapsed_s=watch['whole_elapsed_s'],outer_wall_s=launch['outer_wall_s'],work_done_s=work_end,owned_cleanup_done_s=cleanup_end,
        peak_additional_allocated_bytes=peak,peak_reserved_bytes=max(x['peak_reserved'] for x in alloc),minimum_observed_cuda_free_bytes=minfree,
        native_intake=by('intake')[0],native_final=by('native_final')[0],final_allocator=alloc[-1],timings=timing_rows,compiler_calls=compiler,
        compiler_call_sum_s=sum(x['seconds'] for x in compiler),cuda_initialized=False)
if __name__=='__main__':print(json.dumps(analysis(),indent=2))
