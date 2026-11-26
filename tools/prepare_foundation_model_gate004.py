"""Read-only historical verification and new private complete-group cache seed.

Stdlib only. Never imports Torch, FLA, Triton, NVIDIA or native CUDA APIs.
Existing cache bytes/absolute child paths are preserved; only NEW index paths
are relocated. Execution manifest is DESIGN_ONLY, not an execution authorization.
"""
from __future__ import annotations
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
DESIGN=ROOT/'experiments/FOUNDATION-MODEL-GATE004'
OUT=ROOT/'results/foundation_model_gate004/preparation'
PRIVATE=Path('/home/eldos/.cache/genesis/foundation_kernel_003_deps/triton_model_gate004_run001')


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,d):
    with Path(p).open('x') as f:json.dump(d,f,indent=2,sort_keys=True);f.write('\n')


def verify(mapping,root=ROOT):
    for p,h in mapping.items():
        if sha(root/p)!=h:raise ValueError('Changed historical hash '+p)
    return len(mapping)


def history():
    from tools import foundation_bf16_prepare001 as old
    result={}
    for name in ['SOURCE_SHA256.json','PRESERVED_FILES.json','CPU_EVIDENCE_SHA256.json']:
        result[name]=verify(read(old.DESIGN/name)['sha256'])
    for p in ['results/foundation_bf16_001/run001/RAW_SHA256.json',
              'results/foundation_bf16_001/post_run_audit/POST_RUN_SHA256.json',
              'results/foundation_fp32_backward_005/run001/RAW_SHA256.json']:
        result[p]=verify(read(ROOT/p)['sha256'])
    seed=read(old.DESIGN/'CACHE_SEED.json')
    result['original_FP32_cache']=verify(seed['source_sha256'],Path(seed['source_cache']))
    result['BF16_seed']=verify(seed['sha256'],old.PRIVATE)
    for commit in ['e7ec2af','be76c58','afdbb7e','73c6402','8bc3367']:
        subprocess.run(['git','merge-base','--is-ancestor',commit,'HEAD'],cwd=ROOT,check=True)
    claims=[]
    for name in ['foundation_fp32_backward_005','foundation_bf16_001']:
        p=ROOT/'results'/name/'CAMPAIGN_CLAIM.json';claims.append(dict(path=str(p.relative_to(ROOT)),sha256=sha(p)))
    result['consumed_claims']=claims
    result['GPU_queries']='NONE'
    write(OUT/'HISTORICAL_VERIFICATION.json',result)
    # Every pre-task tracked byte, including historical checkpoints and reports.
    paths=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
    write(DESIGN/'HISTORICAL_SHA256.json',dict(base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),sha256={p:sha(ROOT/p) for p in paths if p}))
    return result


def cache():
    inventory=read(ROOT/'results/foundation_bf16_001/post_run_audit/POST_CACHE_SHA256.json')
    source=Path(inventory['cache']);verify(inventory['sha256'],source)
    assert len(inventory['sha256'])==1109
    assert {str(f.relative_to(source)) for f in source.rglob('*') if f.is_file()}==set(inventory['sha256'])
    if PRIVATE.exists():raise FileExistsError('New private cache required')
    PRIVATE.mkdir(mode=0o700)
    groups=[];copied=set();families=Counter()
    for index in sorted(source.glob('*/__grp__*.json')):
        children=read(index)['child_paths'];gd=index.parent;name=index.name[len('__grp__'):-5]
        meta=read(gd/(name+'.json'))
        assert meta['target']['arch']==89 and meta['triton_version']=='3.7.1'
        assert meta['TRITON_F32_DEFAULT']=='ieee'
        assert any(n.endswith('.cubin') for n in children)
        dest=PRIVATE/gd.name;dest.mkdir(exist_ok=True)
        for n,p in children.items():
            assert Path(n).name==n and Path(p).resolve()==(gd/n).resolve()
            assert str((gd/n).relative_to(source)) in inventory['sha256']
            shutil.copyfile(gd/n,dest/n);copied.add(str((dest/n).relative_to(PRIVATE)))
            assert sha(dest/n)==sha(gd/n)
        write(dest/index.name,dict(child_paths={n:str(dest/n) for n in children}))
        copied.add(str((dest/index.name).relative_to(PRIVATE)))
        source_text=(gd/(name+'.source')).read_text()
        groups.append(dict(directory=gd.name,name=name,specialization_hash=meta['hash'],
                           cubin_sha256=sha(gd/(name+'.cubin')),source_sha256=sha(gd/(name+'.source')),
                           num_warps=meta['num_warps'],num_stages=meta['num_stages'],
                           pointer_types=sorted(set(re.findall(r'!tt.ptr<([^>,]+)',source_text))),
                           metadata_sha256=sha(gd/(name+'.json')),
                           exact_model_reuse='UNKNOWN_UNTIL_EXACT_RUNTIME_KEY_MATCH',
                           head64_qualification='NOT_INHERITED',children=children))
        families[name]+=1
    tunes=[]
    for f in sorted(source.glob('*/*.autotune.json')):
        dest=PRIVATE/f.relative_to(source);dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(f,dest);copied.add(str(dest.relative_to(PRIVATE)))
        tunes.append(dict(path=str(dest.relative_to(PRIVATE)),sha256=sha(dest),record=read(dest)))
    assert len(groups)==136 and len(tunes)==20 and len(copied)==1108
    excluded={k:v for k,v in inventory['sha256'].items() if k not in copied}
    assert len(excluded)==1
    # No orphan IR/PTX admitted; such files only travel inside complete groups.
    verify(inventory['sha256'],source)
    result=dict(source_cache=str(source),source_manifest_sha256=sha(ROOT/'results/foundation_bf16_001/post_run_audit/POST_CACHE_SHA256.json'),
                source_sha256=inventory['sha256'],private_cache=str(PRIVATE),groups=groups,
                autotune_records=tunes,excluded=excluded,
                sha256={p:sha(PRIVATE/p) for p in sorted(copied)},families=dict(families),
                scope='Complete provenance seed only, no model-shape or runtime-selection PASS')
    write(DESIGN/'CACHE_SEED.json',result)
    return dict(groups=len(groups),autotunes=len(tunes),source_files=1109,private_files=1108,excluded=excluded)


def resources():
    rows=[]
    for family,p,m,a,r in [('A',69744640,1536,12,0),('B',68693584,1152,3,9)]:
        weights=2*p+(288 if family=='B' else 0)
        for batch,t,backward in [(1,65,True),(1,33,False),(1,65,False),(1,129,False),(1,257,False),(1,1025,False),(2,257,False)]:
            d=512;vocab=32768;h=8;head=64
            param=weights;grad=weights if backward else 0
            # Explicit conservative planning proxies, NOT allocation bounds.
            acts=batch*t*12*(24*d+8*m)*4 if backward else batch*t*(24*d+8*m)*4
            logits=6*batch*t*vocab
            kv=4*batch*(t+8)*a*2*head
            state=4*batch*r*h*head*head
            conv=2*batch*r*3*d*3
            attn=2*4*batch*h*(t+8)**2  # masked math scenario, per working layer
            gdn=4*batch*max(r,1)*((t+63)//64)*h*head*head*4 if r else 0
            work=64*2**20
            autotune=256*2**20 if r else 0
            safety=256*2**20
            total=sum([param,grad,acts,logits,2*kv,state,conv,attn,gdn,work,autotune,safety])
            rows.append(dict(family=family,batch=batch,tokens=t,backward=backward,
                             parameter_bytes=param,gradient_bytes=grad,activation_proxy=acts,
                             logits_loss_proxy=logits,kv_payload=kv,kv_growth_coexistence=kv,
                             recurrent_state=state,conv_state=conv,attention_workspace_proxy=attn,
                             gdn_workspace_proxy=gdn,generic_workspace_proxy=work,
                             autotuner_l2_flush=autotune,safety_headroom=safety,
                             allocated_planning_sum=total,allocated_cap_proposed=2*2**30,
                             allocator_reserved_slack_proposed=256*2**20,
                             non_allocator_cuda_context_slack_proposed=256*2**20,
                             interpretation='scenario, not measured peak or certified upper bound'))
    assert max(x['allocated_planning_sum'] for x in rows)<2*2**30
    with (OUT/'MEMORY_ESTIMATES.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    # Costs distinguish observed compile-call wall from proposed new workloads.
    costs=read(ROOT/'results/foundation_bf16_001/post_run_audit/CPU_RECOMPUTATION_004.json')['compiler_calls']
    cold=[x['seconds'] for x in costs if x['cache_status']=='COLD_MISS']
    historical_slowest=64.4  # rounded observed FP32-003 WY variant, not model forecast
    scenarios=[]
    for name,n,unit,runtime in [('optimistic_proxy',100,sum(cold)/len(cold),180),
                                ('conditional_proxy',200,max(cold),300),
                                ('conservative_proxy_not_upper_bound',400,historical_slowest,600)]:
        scenarios.append(dict(name=name,assumed_new_compile_calls=n,seconds_per_call=unit,
                              runtime_and_cpu_comparisons_assumed_s=runtime,startup_and_cleanup_s=60,
                              total_s=n*unit+runtime+60))
    write(OUT/'RESOURCE_ESTIMATE.json',dict(memory=rows,measured_bf16_cold_calls=len(cold),
        measured_bf16_cold_wall_s=sum(cold),measured_bf16_worst_call_s=max(cold),
        jit_scenarios=scenarios,fit_within_proposed_2400s='NOT_JUSTIFIED',
        unknown=['Number of exact head64/H8/h0None/sliced/length-specific compiler keys and autotune candidates',
                 'SDPA/cuDNN algorithm startup and model reference execution',
                 'Model gradient/activation and allocator peaks have not been measured on GPU'],
        rationale='Scenarios use declared candidate counts, NOT discovered specialization counts or predictions; no finite upper bound.'))
    return rows


def main():
    OUT.mkdir(parents=True,exist_ok=True);DESIGN.mkdir(parents=True,exist_ok=True)
    h=history();c=cache();r=resources()
    write(OUT/'PREFLIGHT_SUMMARY.json',dict(status='CPU_PREFLIGHT_PASS',history=h,cache=c,
         max_allocated_proxy=max(x['allocated_planning_sum'] for x in r),GPU='NOT_TESTED',JIT='NOT_RUN'))
    print(json.dumps(c))


if __name__=='__main__':main()
